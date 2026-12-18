#include "kernels.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstring>

namespace py = pybind11;

namespace {

// Validate before obtaining raw pointers. In-place arguments must never be cast.
void validate_array(const py::array& a, int ndim, bool writable = false, bool mask = false) {
    if (a.ndim() != ndim || a.size() == 0)
        throw py::value_error("array has invalid dimensions or is empty");
    if (!(a.flags() & py::array::c_style))
        throw py::value_error("native arrays must be C-contiguous");
    if (a.itemsize() <= 0 || reinterpret_cast<std::uintptr_t>(a.data()) % static_cast<std::uintptr_t>(a.itemsize()) != 0)
        throw py::value_error("native arrays must be aligned");
    if (writable && !a.writeable())
        throw py::value_error("output array must be writable");
    if (mask && !a.dtype().is(py::dtype::of<bool>()) && !a.dtype().is(py::dtype::of<unsigned char>()))
        throw py::type_error("mask must have bool or uint8 dtype");
}
void validate_disjoint(std::initializer_list<py::array> arrays) {
    for (auto i = arrays.begin(); i != arrays.end(); ++i)
        for (auto j = i + 1; j != arrays.end(); ++j) {
            auto a = reinterpret_cast<std::uintptr_t>(i->data());
            auto b = reinterpret_cast<std::uintptr_t>(j->data());
            if (a < b + j->nbytes() && b < a + i->nbytes())
                throw py::value_error("mutable arrays must not overlap other inputs");
        }
}
struct ThreadLimit {
#ifdef _OPENMP
    int previous;
    explicit ThreadLimit(int count) : previous(omp_get_max_threads()) {
        if (count > 0) omp_set_num_threads(count);
    }
    ~ThreadLimit() { omp_set_num_threads(previous); }
#else
    explicit ThreadLimit(int) {}
#endif
};

template <typename T>
T* ptr(py::array_t<T> a) {
    return static_cast<T*>(a.request().ptr);
}

template <typename T>
void check_2d(py::array_t<T> a, std::size_t H, std::size_t W) {
    auto r = a.request();
    if (r.ndim != 2 || r.shape[0] != (py::ssize_t)H ||
        r.shape[1] != (py::ssize_t)W)
        throw py::value_error("array must have shape (H, W)");
}

template <typename T>
py::array_t<T> make6(std::size_t H, std::size_t W) {
    return py::array_t<T>({(py::ssize_t)6, (py::ssize_t)H, (py::ssize_t)W});
}

template <typename T>
py::array_t<T> make2(std::size_t H, std::size_t W) {
    return py::array_t<T>({(py::ssize_t)H, (py::ssize_t)W});
}

py::array_t<unsigned char> make_uchar2(std::size_t H, std::size_t W) {
    return py::array_t<unsigned char>({(py::ssize_t)H, (py::ssize_t)W});
}

} // namespace

// ---------------------------------------------------------------------------
// step_full: one full synchronous step. Overloaded for float32 / float64.
// Python-API validation/array access stays under the GIL; the compute kernel
// runs with the GIL released (no Python API/object access, only raw buffers).
// ---------------------------------------------------------------------------

template <typename T>
T step_full_impl(py::array_t<T> altitude, py::array_t<T> thickness,
                 py::array_t<T> soil_depth, py::array_t<T> kinetic_head,
                 py::array_t<T> momentum_x, py::array_t<T> momentum_y,
                 py::array_t<T> barycentre_x, py::array_t<T> barycentre_y,
                 py::array inside, double pc, double pt, double rho,
                 double alpha_scale, double pml, double pwr,
                 double adh_air, double pf_air, double pmt_air, double per_air,
                 double ptd_air, double ped_air, double shift_friction_air,
                 double adh_w, double pf_w, double pmt_w, double per_w,
                 double ptd_w, double ped_w, double shift_friction_w,
                 double rho_water, double water_level, int has_water_level, int cpp_threads,
                 bool limit_transfers, sciddica::kernels::ActiveSet* active) {
    validate_array(altitude, 2, true);
    validate_array(thickness, 2, true);
    validate_array(soil_depth, 2, true);
    validate_array(kinetic_head, 2, true);
    validate_array(momentum_x, 2, true);
    validate_array(momentum_y, 2, true);
    validate_array(barycentre_x, 2, true);
    validate_array(barycentre_y, 2, true);
    validate_array(inside, 3, false, true);
    check_2d(thickness, altitude.shape(0), altitude.shape(1));
    check_2d(soil_depth, altitude.shape(0), altitude.shape(1));
    check_2d(kinetic_head, altitude.shape(0), altitude.shape(1));
    check_2d(momentum_x, altitude.shape(0), altitude.shape(1));
    check_2d(momentum_y, altitude.shape(0), altitude.shape(1));
    check_2d(barycentre_x, altitude.shape(0), altitude.shape(1));
    check_2d(barycentre_y, altitude.shape(0), altitude.shape(1));
    if (inside.shape(0) != 6 || inside.shape(1) != altitude.shape(0) || inside.shape(2) != altitude.shape(1)) throw py::value_error("neighbor shape mismatch");
    validate_disjoint({altitude, thickness, soil_depth, kinetic_head, momentum_x, momentum_y, barycentre_x, barycentre_y, inside});
    if (cpp_threads < 0) throw py::value_error("cpp_threads must be nonnegative");

    auto ra = altitude.request();
    std::size_t H = (std::size_t)ra.shape[0];
    std::size_t W = (std::size_t)ra.shape[1];
    check_2d(thickness, H, W);
    check_2d(soil_depth, H, W);
    check_2d(kinetic_head, H, W);
    check_2d(momentum_x, H, W);
    check_2d(momentum_y, H, W);
    check_2d(barycentre_x, H, W);
    check_2d(barycentre_y, H, W);

    auto ri = inside.request();
    if (ri.ndim != 3 || ri.shape[0] != 6 || ri.shape[1] != (py::ssize_t)H ||
        ri.shape[2] != (py::ssize_t)W)
        throw py::value_error("inside must have shape (6, H, W)");

    // Resolve raw pointers / values while the GIL is held (uses pybind11 accessors).
    T* p_alt = ptr(altitude); T* p_th = ptr(thickness); T* p_soil = ptr(soil_depth);
    T* p_kh = ptr(kinetic_head); T* p_mx = ptr(momentum_x); T* p_my = ptr(momentum_y);
    T* p_bx = ptr(barycentre_x); T* p_by = ptr(barycentre_y);
    auto* p_in = static_cast<unsigned char*>(ri.ptr);

    T ret;
    {
        py::gil_scoped_release release;
        ThreadLimit thread_limit(cpp_threads);
        using namespace sciddica::kernels;
        auto advance = [&](T** v, const unsigned char* mask, std::size_t h,
                           std::size_t w, const std::size_t* links) {
            return step_full<T>(
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], mask,
                pc, pt, rho, alpha_scale, pml, pwr,
                adh_air, pf_air, pmt_air, per_air, ptd_air, ped_air,
                shift_friction_air, adh_w, pf_w, pmt_w, per_w, ptd_w, ped_w,
                shift_friction_w, rho_water, water_level, has_water_level,
                limit_transfers, h, w, links);
        };
        T* state[] = {p_alt, p_th, p_soil, p_kh, p_mx, p_my, p_bx, p_by};
        ret = active ? advance_compact(state, p_in, H, W, *active, advance)
                      : advance(state, p_in, H, W, nullptr);
    }
    return ret;
}

#define BIND_STEP_FULL(T)                                                   \
    m.def("step_full", &step_full_impl<T>,                                  \
          py::arg("altitude").noconvert(), py::arg("thickness").noconvert(),                        \
          py::arg("soil_depth").noconvert(), py::arg("kinetic_head").noconvert(),                   \
          py::arg("momentum_x").noconvert(), py::arg("momentum_y").noconvert(),                     \
          py::arg("barycentre_x").noconvert(), py::arg("barycentre_y").noconvert(),                 \
          py::arg("inside").noconvert(), py::arg("pc"), py::arg("pt"),                  \
          py::arg("rho"), py::arg("alpha_scale"), py::arg("pml"),           \
          py::arg("pwr"), py::arg("adh_air"), py::arg("pf_air"),            \
          py::arg("pmt_air"), py::arg("per_air"), py::arg("ptd_air"),       \
          py::arg("ped_air"), py::arg("shift_friction_air"),                \
          py::arg("adh_w"), py::arg("pf_w"), py::arg("pmt_w"),              \
          py::arg("per_w"), py::arg("ptd_w"), py::arg("ped_w"),             \
          py::arg("shift_friction_w"), py::arg("rho_water"),                \
          py::arg("water_level"), py::arg("has_water_level"), py::arg("cpp_threads") = 0, \
          py::arg("limit_transfers") = true, py::arg("active") = nullptr,                                \
          "Advance the cellular automaton one synchronous step (full grid).")

// ---------------------------------------------------------------------------
// record_impact
// ---------------------------------------------------------------------------

template <typename T>
void record_impact_impl(py::array_t<T> thickness, py::array mask,
                        double impact_threshold) {
    validate_array(thickness, 2, false);
    validate_array(mask, 2, true, true);
    if (mask.shape(0) != thickness.shape(0) || mask.shape(1) != thickness.shape(1)) throw py::value_error("mask shape mismatch");
    validate_disjoint({thickness, mask});

    auto r = thickness.request();
    std::size_t H = (std::size_t)r.shape[0];
    std::size_t W = (std::size_t)r.shape[1];
    std::size_t n = H * W;
    auto rm = mask.request();
    if (rm.ndim != 2 || rm.shape[0] != (py::ssize_t)H ||
        rm.shape[1] != (py::ssize_t)W)
        throw py::value_error("mask must have shape (H, W)");
    const T* p_th = ptr(thickness);
    auto* p_mask = static_cast<unsigned char*>(rm.ptr);
    {
        py::gil_scoped_release release;
        sciddica::kernels::record_impact(p_mask, p_th, n, (T)impact_threshold);
    }
}

#define BIND_RECORD_IMPACT(T)                                               \
    m.def("record_impact", &record_impact_impl<T>,                          \
          py::arg("thickness").noconvert(), py::arg("mask").noconvert(), py::arg("impact_threshold"),\
          "Extend the maximum impact mask with currently impacted cells.")

// ---------------------------------------------------------------------------
// shift_fraction
// ---------------------------------------------------------------------------

template <typename T>
py::tuple shift_fraction_impl(
    py::array_t<T> kinetic_head, py::array_t<T> source_surface,
    py::array_t<T> neighbour_surface, py::array_t<T> barycentre_x,
    py::array_t<T> barycentre_y, py::array_t<T> shift_friction,
    py::array submerged, py::array active, double spacing, double pt,
    double g, double g_sub, double wr, double eps) {
    validate_array(kinetic_head, 2, false);
    validate_array(source_surface, 2, false);
    validate_array(barycentre_x, 2, false);
    validate_array(barycentre_y, 2, false);
    validate_array(shift_friction, 2, false);
    validate_array(neighbour_surface, 3, false, false);
    validate_array(submerged, 2, false, true);
    check_2d(source_surface, kinetic_head.shape(0), kinetic_head.shape(1));
    check_2d(barycentre_x, kinetic_head.shape(0), kinetic_head.shape(1));
    check_2d(barycentre_y, kinetic_head.shape(0), kinetic_head.shape(1));
    check_2d(shift_friction, kinetic_head.shape(0), kinetic_head.shape(1));
    if (submerged.shape(0) != kinetic_head.shape(0) || submerged.shape(1) != kinetic_head.shape(1)) throw py::value_error("mask shape mismatch");
    if (neighbour_surface.shape(0) != 6 || neighbour_surface.shape(1) != kinetic_head.shape(0) || neighbour_surface.shape(2) != kinetic_head.shape(1)) throw py::value_error("neighbor shape mismatch");
    if (!active.is_none()) validate_array(active, 2, false, true);

    auto rk = kinetic_head.request();
    std::size_t H = (std::size_t)rk.shape[0];
    std::size_t W = (std::size_t)rk.shape[1];
    std::size_t n = H * W;

    auto rs = submerged.request();
    if (rs.ndim != 2 || rs.shape[0] != (py::ssize_t)H ||
        rs.shape[1] != (py::ssize_t)W)
        throw py::value_error("submerged must have shape (H, W)");

    std::vector<unsigned char> act(n, 1);
    if (!active.is_none()) {
        auto ra = active.request();
        if (ra.ndim != 2 || ra.shape[0] != (py::ssize_t)H ||
            ra.shape[1] != (py::ssize_t)W)
            throw py::value_error("active must have shape (H, W)");
        const unsigned char* ap = static_cast<const unsigned char*>(ra.ptr);
        for (std::size_t i = 0; i < n; ++i)
            act[i] = ap[i] ? (unsigned char)1 : (unsigned char)0;
    }

    py::array_t<T> fractions = make6<T>(H, W);
    py::array_t<T> travelled = make6<T>(H, W);
    py::array_t<T> heads = make6<T>(H, W);
    py::array_t<T> ibx = make6<T>(H, W);
    py::array_t<T> iby = make6<T>(H, W);
    py::array_t<T> ebx = make6<T>(H, W);
    py::array_t<T> eby = make6<T>(H, W);

    sciddica::kernels::shift_kernel(ptr(kinetic_head), ptr(source_surface),
                          ptr(neighbour_surface), ptr(barycentre_x),
                          ptr(barycentre_y), ptr(shift_friction),
                          static_cast<const unsigned char*>(rs.ptr),
                          act.data(), spacing, pt, g, g_sub, wr,
                          sciddica::kernels::DIRECTION_X, sciddica::kernels::DIRECTION_Y, eps,
                          ptr(fractions), ptr(travelled), ptr(heads),
                          ptr(ibx), ptr(iby), ptr(ebx), ptr(eby), n);

    return py::make_tuple(fractions, travelled, heads, ibx, iby, ebx, eby);
}

#define BIND_SHIFT_FRACTION(T)                                              \
    m.def("shift_fraction", &shift_fraction_impl<T>,                        \
          py::arg("kinetic_head").noconvert(), py::arg("source_surface").noconvert(),               \
          py::arg("neighbour_surface").noconvert(), py::arg("barycentre_x").noconvert(),            \
          py::arg("barycentre_y").noconvert(), py::arg("shift_friction").noconvert(),               \
          py::arg("submerged").noconvert(), py::arg("active").noconvert(), py::arg("spacing"),       \
          py::arg("pt"), py::arg("g"), py::arg("g_sub"), py::arg("wr"),      \
          py::arg("eps"),                                                   \
          "Shift kernel: external fraction, travelled, heads, barycentres.")

// ---------------------------------------------------------------------------
// minimization_algorithm
// ---------------------------------------------------------------------------

template <typename T>
py::array_t<T> minimization_algorithm_impl(
    py::array_t<T> movable_mass, py::array_t<T> central_unmovable_height,
    py::array_t<T> neighbour_heights, py::array allowed, double eps_d) {
    validate_array(movable_mass, 2, false);
    validate_array(central_unmovable_height, 2, false);
    validate_array(neighbour_heights, 3, false, false);
    validate_array(allowed, 3, false, true);
    check_2d(central_unmovable_height, movable_mass.shape(0), movable_mass.shape(1));
    if (neighbour_heights.shape(0) != 6 || neighbour_heights.shape(1) != movable_mass.shape(0) || neighbour_heights.shape(2) != movable_mass.shape(1)) throw py::value_error("neighbor shape mismatch");
    if (allowed.shape(0) != 6 || allowed.shape(1) != movable_mass.shape(0) || allowed.shape(2) != movable_mass.shape(1)) throw py::value_error("neighbor shape mismatch");

    auto rm = movable_mass.request();
    std::size_t H = (std::size_t)rm.shape[0];
    std::size_t W = (std::size_t)rm.shape[1];
    std::size_t n = H * W;
    if (!(eps_d > 0) || !std::isfinite(eps_d)) throw py::value_error("eps must be finite and positive");
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr(movable_mass)[i]) || ptr(movable_mass)[i] < -eps_d ||
            !std::isfinite(ptr(central_unmovable_height)[i]))
            throw py::value_error("MA mass/centre must be finite and mass nonnegative");
    }
    T eps = (T)eps_d;

    auto rc = central_unmovable_height.request();
    auto rn = neighbour_heights.request();
    auto ra = allowed.request();
    if (rc.ndim != 2 || rc.shape[0] != (py::ssize_t)H ||
        rc.shape[1] != (py::ssize_t)W)
        throw py::value_error("central_unmovable_height must be (H, W)");
    if (rn.ndim != 3 || rn.shape[0] != 6 || rn.shape[1] != (py::ssize_t)H ||
        rn.shape[2] != (py::ssize_t)W)
        throw py::value_error("neighbour_heights must be (6, H, W)");
    if (ra.ndim != 3 || ra.shape[0] != 6 || ra.shape[1] != (py::ssize_t)H ||
        ra.shape[2] != (py::ssize_t)W)
        throw py::value_error("allowed must be (6, H, W)");

    py::array_t<T> outflow = make6<T>(H, W);
    sciddica::kernels::minimization_algorithm(ptr(movable_mass),
                                    ptr(central_unmovable_height),
                                    ptr(neighbour_heights),
                                    static_cast<const unsigned char*>(ra.ptr),
                                    ptr(outflow), H, W, eps);
    return outflow;
}

#define BIND_MINIMIZATION(T)                                                \
    m.def("minimization_algorithm", &minimization_algorithm_impl<T>,        \
          py::arg("movable_mass").noconvert(), py::arg("central_unmovable_height").noconvert(),     \
          py::arg("neighbour_heights").noconvert(), py::arg("allowed").noconvert(),                 \
          py::arg("eps"),                                                   \
          "Minimization Algorithm of the Differences.")

// ---------------------------------------------------------------------------
// momentum_elevation_correction
// ---------------------------------------------------------------------------

template <typename T>
py::array_t<T> momentum_elevation_correction_impl(
    py::array_t<T> thickness, py::array_t<T> momentum_x,
    py::array_t<T> momentum_y, py::array_t<T> kinetic_head,
    py::array_t<T> barycentre_x, py::array_t<T> barycentre_y,
    double spacing, double pt, double g, double alpha_scale, double eps_d) {
    validate_array(thickness, 2, false);
    validate_array(momentum_x, 2, false);
    validate_array(momentum_y, 2, false);
    validate_array(kinetic_head, 2, false);
    validate_array(barycentre_x, 2, false);
    validate_array(barycentre_y, 2, false);
    check_2d(momentum_x, thickness.shape(0), thickness.shape(1));
    check_2d(momentum_y, thickness.shape(0), thickness.shape(1));
    check_2d(kinetic_head, thickness.shape(0), thickness.shape(1));
    check_2d(barycentre_x, thickness.shape(0), thickness.shape(1));
    check_2d(barycentre_y, thickness.shape(0), thickness.shape(1));

    auto r = thickness.request();
    std::size_t H = (std::size_t)r.shape[0];
    std::size_t W = (std::size_t)r.shape[1];
    double alpha = alpha_scale * 2.0 * pt / spacing;
    T eps = (T)eps_d;
    py::array_t<T> out = make6<T>(H, W);
    sciddica::kernels::momentum_elevation_correction(ptr(thickness), ptr(momentum_x),
                                           ptr(momentum_y), ptr(kinetic_head),
                                           ptr(barycentre_x), ptr(barycentre_y),
                                           ptr(out), H, W, spacing, pt, g,
                                           alpha, (double)eps);
    return out;
}

#define BIND_MOMENTUM(T)                                                    \
    m.def("momentum_elevation_correction", &momentum_elevation_correction_impl<T>,\
          py::arg("thickness").noconvert(), py::arg("momentum_x").noconvert(), py::arg("momentum_y").noconvert(),\
          py::arg("kinetic_head").noconvert(), py::arg("barycentre_x").noconvert(),                 \
          py::arg("barycentre_y").noconvert(), py::arg("spacing"), py::arg("pt"),       \
          py::arg("g"), py::arg("alpha_scale"), py::arg("eps"),             \
          "SS3 fictitious-slope elevation correction.")

// ---------------------------------------------------------------------------
// geometry: shifted / neighbour_stack
// ---------------------------------------------------------------------------

template <typename T>
py::array_t<T> shifted_impl(py::array_t<T> array, int dq, int dr,
                            T fill_value) {
    validate_array(array, 2, false);

    auto r = array.request();
    std::size_t H = (std::size_t)r.shape[0];
    std::size_t W = (std::size_t)r.shape[1];
    py::array_t<T> out = make2<T>(H, W);
    sciddica::kernels::shifted(ptr(array), ptr(out), H, W, dq, dr, fill_value);
    return out;
}

template <typename T>
py::array_t<T> neighbour_stack_impl(py::array_t<T> array, T fill_value) {
    validate_array(array, 2, false);

    auto r = array.request();
    std::size_t H = (std::size_t)r.shape[0];
    std::size_t W = (std::size_t)r.shape[1];
    py::array_t<T> out = make6<T>(H, W);
    sciddica::kernels::neighbour_stack(ptr(array), ptr(out), H, W, fill_value);
    return out;
}

#define BIND_SHIFTED(T)                                                     \
    m.def("shifted", &shifted_impl<T>, py::arg("array").noconvert(), py::arg("dq"),      \
          py::arg("dr"), py::arg("fill_value"),                             \
          "Shift a 2-D array by (dq, dr) without wrapping (geometry).")

#define BIND_NEIGHBOUR_STACK(T)                                             \
    m.def("neighbour_stack", &neighbour_stack_impl<T>,                      \
          py::arg("array").noconvert(), py::arg("fill_value"),                          \
          "Stack the six neighbours into a (6, H, W) array.")

// ---------------------------------------------------------------------------
// mobilize_soil
// ---------------------------------------------------------------------------

template <typename T>
py::tuple mobilize_soil_impl(py::array_t<T> altitude, py::array_t<T> thickness,
                             py::array_t<T> soil_depth,
                             py::array_t<T> kinetic_head,
                             py::array_t<T> momentum_x,
                             py::array_t<T> momentum_y,
                             double water_level, int has_water_level,
                             double eps_d,
                             double adh_air, double pf_air, double pmt_air,
                             double per_air, double ptd_air, double ped_air,
                             double shift_friction_air,
                             double adh_w, double pf_w, double pmt_w,
                             double per_w, double ptd_w, double ped_w,
                             double shift_friction_w) {
    validate_array(altitude, 2, true);
    validate_array(thickness, 2, true);
    validate_array(soil_depth, 2, true);
    validate_array(kinetic_head, 2, true);
    validate_array(momentum_x, 2, true);
    validate_array(momentum_y, 2, true);
    check_2d(thickness, altitude.shape(0), altitude.shape(1));
    check_2d(soil_depth, altitude.shape(0), altitude.shape(1));
    check_2d(kinetic_head, altitude.shape(0), altitude.shape(1));
    check_2d(momentum_x, altitude.shape(0), altitude.shape(1));
    check_2d(momentum_y, altitude.shape(0), altitude.shape(1));
    validate_disjoint({altitude, thickness, soil_depth, kinetic_head, momentum_x, momentum_y});

    auto r = altitude.request();
    std::size_t H = (std::size_t)r.shape[0];
    std::size_t W = (std::size_t)r.shape[1];
    std::size_t n = H * W;
    T eps = (T)eps_d;

    std::vector<unsigned char> sub(n);
    for (std::size_t i = 0; i < n; ++i)
        sub[i] = has_water_level && (double)ptr(altitude)[i] < water_level
                     ? 1
                     : 0;

    std::vector<T> adh(n), pf(n), pmt(n), per(n), ptd(n), ped(n),
        friction(n);
    sciddica::kernels::medium_arrays(sub.data(), n,
                           adh_air, pf_air, pmt_air, per_air, ptd_air, ped_air,
                           shift_friction_air,
                           adh_w, pf_w, pmt_w, per_w, ptd_w, ped_w,
                           shift_friction_w,
                           adh.data(), pf.data(), pmt.data(), per.data(),
                           ptd.data(), ped.data(), friction.data());

    std::vector<T> above_threshold(n), erosion(n), head_after_erosion(n),
        dilution(n), new_head(n), mass_ratio(n), velocity_scale(n),
        momentum_scale(n);
    for (std::size_t i = 0; i < n; ++i) {
        T v = ptr(kinetic_head)[i] - pmt[i];
        above_threshold[i] = v > T(0) ? v : T(0);
    }
    for (std::size_t i = 0; i < n; ++i) {
        T e = per[i] * above_threshold[i];
        if (e > ptr(soil_depth)[i])
            e = ptr(soil_depth)[i];
        if (!(ptr(thickness)[i] > eps))
            e = T(0);
        if (e < T(0))
            e = T(0);
        erosion[i] = e;
    }
    for (std::size_t i = 0; i < n; ++i) {
        T v = ptr(kinetic_head)[i] - ped[i] * above_threshold[i];
        head_after_erosion[i] = v < T(0) ? T(0) : v;
    }
    for (std::size_t i = 0; i < n; ++i) {
        T denom = ptr(thickness)[i] + erosion[i];
        dilution[i] = (denom > eps) ? (ptr(thickness)[i] / denom) : T(1);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (erosion[i] > eps)
            new_head[i] = head_after_erosion[i] * dilution[i];
        else
            new_head[i] = ptr(kinetic_head)[i];
    }
    for (std::size_t i = 0; i < n; ++i) {
        mass_ratio[i] = (ptr(thickness)[i] > eps)
                            ? ((ptr(thickness)[i] + erosion[i]) /
                               ptr(thickness)[i])
                            : T(1);
        T ratio = (ptr(kinetic_head)[i] > eps)
                      ? (new_head[i] / ptr(kinetic_head)[i])
                      : T(1);
        velocity_scale[i] = (T)std::sqrt((double)ratio);
        momentum_scale[i] = mass_ratio[i] * velocity_scale[i];
    }
    for (std::size_t i = 0; i < n; ++i) {
        ptr(altitude)[i] = ptr(altitude)[i] - erosion[i];
        T sd = ptr(soil_depth)[i] - erosion[i];
        ptr(soil_depth)[i] = sd < T(0) ? T(0) : sd;
        ptr(thickness)[i] = ptr(thickness)[i] + erosion[i];
        ptr(kinetic_head)[i] = new_head[i];
        ptr(momentum_x)[i] = ptr(momentum_x)[i] * momentum_scale[i];
        ptr(momentum_y)[i] = ptr(momentum_y)[i] * momentum_scale[i];
    }

    for (std::size_t i = 0; i < n; ++i)
        sub[i] = has_water_level && (double)ptr(altitude)[i] < water_level
                     ? 1
                     : 0;
    sciddica::kernels::medium_arrays(sub.data(), n,
                           adh_air, pf_air, pmt_air, per_air, ptd_air, ped_air,
                           shift_friction_air,
                           adh_w, pf_w, pmt_w, per_w, ptd_w, ped_w,
                           shift_friction_w,
                           adh.data(), pf.data(), pmt.data(), per.data(),
                           ptd.data(), ped.data(), friction.data());

    py::array_t<unsigned char> out_sub = make_uchar2(H, W);
    std::memcpy(ptr(out_sub), sub.data(), n);
    py::array_t<T> out_adh = make2<T>(H, W);
    py::array_t<T> out_pf = make2<T>(H, W);
    py::array_t<T> out_ptd = make2<T>(H, W);
    py::array_t<T> out_friction = make2<T>(H, W);
    std::memcpy(ptr(out_adh), adh.data(), n * sizeof(T));
    std::memcpy(ptr(out_pf), pf.data(), n * sizeof(T));
    std::memcpy(ptr(out_ptd), ptd.data(), n * sizeof(T));
    std::memcpy(ptr(out_friction), friction.data(), n * sizeof(T));

    return py::make_tuple(out_sub, out_adh, out_pf, out_ptd, out_friction);
}

#define BIND_MOBILIZE_SOIL(T)                                               \
    m.def("mobilize_soil", &mobilize_soil_impl<T>,                          \
          py::arg("altitude").noconvert(), py::arg("thickness").noconvert(), py::arg("soil_depth").noconvert(),  \
          py::arg("kinetic_head").noconvert(), py::arg("momentum_x").noconvert(),                   \
          py::arg("momentum_y").noconvert(), py::arg("water_level"),                    \
          py::arg("has_water_level"), py::arg("eps"),                       \
          py::arg("adh_air"), py::arg("pf_air"), py::arg("pmt_air"),         \
          py::arg("per_air"), py::arg("ptd_air"), py::arg("ped_air"),        \
          py::arg("shift_friction_air"),                                    \
          py::arg("adh_w"), py::arg("pf_w"), py::arg("pmt_w"),               \
          py::arg("per_w"), py::arg("ptd_w"), py::arg("ped_w"),              \
          py::arg("shift_friction_w"),                                      \
          "Soil mobilization (mutates state; returns submerged, adh, pf,"   \
          " ptd, friction).")

PYBIND11_MODULE(sciddica_ss3_cpp, m) {
    m.doc() = "SCIDDICA-SS3 C++ kernels";
    m.attr("__version__") = "0.2.0";
    m.attr("ABI_VERSION") = 7;
    using sciddica::kernels::ActiveSet;
    py::class_<ActiveSet>(m, "ActiveSet")
        .def(py::init<>())
        .def("indices", [](ActiveSet& set) {
            std::lock_guard<std::mutex> lock(set.guard);
            return py::array_t<std::size_t>(set.cells.size(), set.cells.data());
        });

    BIND_STEP_FULL(float);
    BIND_STEP_FULL(double);
    BIND_RECORD_IMPACT(float);
    BIND_RECORD_IMPACT(double);
    BIND_SHIFT_FRACTION(float);
    BIND_SHIFT_FRACTION(double);
    BIND_MINIMIZATION(float);
    BIND_MINIMIZATION(double);
    BIND_MOMENTUM(float);
    BIND_MOMENTUM(double);
    BIND_SHIFTED(float);
    BIND_SHIFTED(double);
    BIND_NEIGHBOUR_STACK(float);
    BIND_NEIGHBOUR_STACK(double);
    BIND_MOBILIZE_SOIL(float);
    BIND_MOBILIZE_SOIL(double);
}
