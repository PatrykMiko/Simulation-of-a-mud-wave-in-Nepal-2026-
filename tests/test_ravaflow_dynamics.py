import csv
import math
import os
from pathlib import Path
import subprocess

import pytest

from ravaflow import objective as O


def summary(arrival=350, speed=22, **changes):
    return dict(id=O.load()['points'][0]['id'],arrival_s=arrival,speed_m_s=speed,
                speed_samples=13,window_complete=True,**changes)


def test_feasibility_then_iou():
    spec=O.load()
    bad=O.score(.9,[summary(5000)],spec)
    good=O.score(.2,[summary()],spec)
    fast=O.score(.3,[summary(200,40)],spec)
    assert bad['objective_score'] < good['objective_score'] < fast['objective_score']
    assert not bad['dynamics_pass'] and fast['dynamics_pass']
    assert O.score(.3,[summary()],spec)['objective_score']==fast['objective_score']
    for arrival,speed in [(350/5,22/5),(1750,110)]:
        assert O.score(.3,[summary(arrival,speed)],spec)['dynamics_pass']
    for arrival,speed in [(1751,22),(350,111),(None,None)]:
        assert not O.score(.9,[summary(arrival,speed)],spec)['dynamics_pass']


def test_missing_points_and_invalid_scores():
    spec=O.load()
    for iou in (math.nan,math.inf,-.1,1.1):
        with pytest.raises(ValueError): O.score(iou,[summary()],spec)
    with pytest.raises(ValueError): O.score(.5,[],spec)
    spec['points'][0]['arrival_tolerance_factor']=1
    with pytest.raises(ValueError): O.validate(spec)


def test_first_wave_only_and_dry_series(tmp_path):
    spec=O.load()
    path=tmp_path/'dynamics.csv'
    with path.open('w') as f:
        writer=csv.writer(f)
        for t in range(5,1001,5):
            wet=3 if t>=350 else 0
            speed=22 if t<=410 else 1000  # Late spike cannot rescue or spoil first-wave score.
            writer.writerow([t,0,wet,wet*2,wet*2*speed])
    result=O.evaluate(path,.4,spec)
    assert result['dynamics_pass']
    assert result['dynamics'][0]['speed_m_s']==22
    assert result['dynamics'][0]['arrival_s']==350
    path.write_text('5,0,0,0,0\n10,0,0,0,0\n')
    assert not O.evaluate(path,.9,spec)['dynamics_pass']
    path.write_text('350,0,3,6,132\n')
    assert not O.evaluate(path,.9,spec)['dynamics_pass']
    path.write_text('5,0,3,6,nan\n')
    with pytest.raises(ValueError): O.evaluate(path,.9,spec)
    path.write_text('5,0,3,6,132\n5,0,3,6,132\n')
    with pytest.raises(ValueError): O.evaluate(path,.9,spec)


def test_native_frequent_sampler(tmp_path):
    src=Path(__file__).resolve().parents[1]/'ravaflow'
    spec=tmp_path/'spec'
    spec.write_text('1 5 1\n3 0 1 2\n')
    program=tmp_path/'test.c'
    program.write_text('''
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
struct { int M,N,IMAX,MODEL; } sico={1,3,3,7};
int main(void) {
 int cdomain2[3]={0},px[3]={0},py[3]={0,1,2},ccontinue=1;
 float awt[3][33]={{0}};
 double tmax=30;
 for(int i=0;i<3;i++) {awt[i][0]=1;awt[i][6]=1;awt[i][16]=2;awt[i][13]=20;awt[i][15]=24;}
 for(double tsum=1;tsum<=30;tsum++) {
#include "dynamics.c.inc"
 }
 return 0;
}
''')
    binary=tmp_path/'test'
    subprocess.run(['cc','-I',str(src),str(program),'-lm','-o',str(binary)],check=True)
    out=tmp_path/'dynamics.csv'
    subprocess.run([binary],check=True,env={**os.environ,'NEPAL_DYNAMICS_SPEC':str(spec),'NEPAL_DYNAMICS_CSV':str(out)})
    rows=list(csv.reader(out.open()))
    assert [float(r[0]) for r in rows]==[1,5,10,15,20,25,30]
    assert all(float(r[4])/float(r[3])==22 for r in rows)
