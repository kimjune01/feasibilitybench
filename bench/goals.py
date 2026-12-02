# SPDX-License-Identifier: GPL-3.0-only
"""Geometric completion predicates shared by tests and the GPU evaluator.

For fastening these are explicitly documented mechanical abstractions,
not claims of realistic torque, electrical connection, or retention strength.
"""
import math

def inside(pos,region,margin=0):
    return all(region[2*i]+margin<=pos[i]<=region[2*i+1]-margin for i in range(3))

def upright(state,tolerance=.94):
    w,x,y,z=state.get('quat',[1,0,0,0])
    return 1-2*(x*x+y*y)>tolerance

def yaw(state):
    w,x,y,z=state.get('quat',[1,0,0,0])
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def geometric_goal(g,states):
    kind=g['kind']
    pos=lambda name:states[name]['pos']
    if kind=='button':
        return g['rest_z']-pos(g['body'])[2]>=g['press_depth']
    if kind=='buttons':  # every one held down at once
        return all(g['rest_z']-pos(b)[2]>=g['press_depth'] for b in g['bodies'])
    if kind=='low':  # IF47: the domino's centre this low: it has fallen over
        return pos(g['body'])[2]<=g['z']
    if kind=='height':  # IF46: the ball's centre this high: it touches the bell
        return pos(g['body'])[2]>=g['z']
    if kind=='lights':  # IF45: the lights are state, not geometry; TaskMonitor keeps them (bench/lights.py)
        raise ValueError('A lights goal depends on press history; score it with TaskMonitor')
    if kind=='insert':
        s=states[g['body']];p=s['pos']
        return (math.dist(p[:2],g['center'])<g['xy_tolerance'] and upright(s)
                and abs(p[2]-g['seat_z'])<g['z_tolerance'] and p[2]+g['tip_offset']<=g['engage_z'])
    if kind=='clip':  # the point (the neck's axis) inside the clip's straight pocket, in the clip's frame
        c=states[g['body']];w,x,y,z=c['quat']
        r=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
        d=[g['point'][i]-c['pos'][i] for i in range(3)]
        p=[sum(r[j][i]*d[j] for j in range(3)) for i in range(3)]  # R^T d
        x0,x1,yh,zh=g['pocket']
        return bool(x0<=p[0]<=x1 and abs(p[1])<=yh and abs(p[2])<=zh and upright(c,g['tilt']))
    if kind=='lidded':  # the ball inside the box, and the lid on: at its seat within tolerances, level
        b=pos(g['ball']);r=g['interior'];l=states[g['lid']];p=l['pos'];t=g['seat']
        within=r[0]<=b[0]<=r[1] and r[2]<=b[1]<=r[3] and r[4]<=b[2]<=r[5]
        return bool(within and math.dist(p[:2],t[:2])<g['xy_tolerance'] and abs(p[2]-t[2])<g['z_tolerance']
                    and upright(l,g['level']))
    if kind=='cover':  # seated: at the target within the tolerances (IF10: xy 3 mm, height 1 mm) and level
        p=pos(g['body']);t=g['target']
        if 'z_tolerance' in g:
            return (math.dist(p[:2],t[:2])<g['xy_tolerance'] and abs(p[2]-t[2])<g['z_tolerance']
                    and upright(states[g['body']],g['level']))
        return math.dist(p,t)<.008 and upright(states[g['body']],.98)
    if kind=='groove':
        p=pos(g['body'])
        return g['groove_present'] and math.dist(p,g['target'])<.005 and upright(states[g['body']],.98)
    if kind=='ring':
        p=pos('ring')
        return math.dist(p[:2],g['rod_center'])>g['ring_outer_radius']+g['stop_radius']+.01 and .75<p[2]<1.3
    if kind=='stack':
        a=states['block_A']
        if 'half_size' in g:
            # The whole top-view footprint of A must lie inside the square, not just its center.
            w,x,y,z=a.get('quat',[1,0,0,0]);h=g['half_size']
            r=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
            corners=[[a['pos'][i]+sum(r[i][j]*c[j] for j in range(3)) for i in range(3)]
                     for c in [(sx*h,sy*h,sz*h) for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]]
            placed=all(g['region'][0]<=c[0]<=g['region'][1] and g['region'][2]<=c[1]<=g['region'][3] for c in corners) \
                and g['region'][4]<=a['pos'][2]<=g['region'][5]
        else:
            placed=inside(a['pos'],g['region'],.024)
        return placed and math.dist(pos('block_B'),g['protected_start'])<.003
    if kind=='transfer':return inside(pos(g['body']),g['region'],g.get('margin',.015))
    if kind=='raised':  # every listed point of the body (its frame) at or above z: clear of everything below
        s=states[g['body']];w,x,y,z=s['quat']
        r=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
        return min(s['pos'][2]+sum(r[2][j]*p[j] for j in range(3)) for p in g['points'])>=g['z']
    if kind=='level':  # resting right side up and level at the target height, inside the region (xy)
        s=states[g['body']];p=s['pos'];r=g['region']
        return bool(abs(p[2]-g['z'])<=g['z_tolerance'] and upright(s,math.cos(g['tilt_rad']))
                    and r[0]<=p[0]<=r[1] and r[2]<=p[1]<=r[3])
    if kind=='dock':
        # The tip point sits `offset` along the body's frame; the linkage is planar, so only xy counts.
        s=states[g['body']];w,x,y,z=s['quat'];ox=g['offset'][0];h=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        tip=(s['pos'][0]+ox*math.cos(h),s['pos'][1]+ox*math.sin(h))
        return math.dist(tip,g['center'][:2])<=g['radius']
    if kind=='tip':  # any of the points `offsets` in the body's frame (any orientation) within `radius` of `center`
        s=states[g['body']];w,x,y,z=s['quat']
        r=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
        tips=[[s['pos'][i]+sum(r[i][j]*o[j] for j in range(3)) for i in range(3)] for o in g['offsets']]
        return any(math.dist(t,g['center'])<=g['radius'] for t in tips)
    if kind=='turn':
        return yaw(states[g['body']])>=g['angle']  # counterclockwise seen from above
    if kind=='screw_turn':
        # Angular threshold is a proxy only. It cannot certify removal/clamping.
        return states.get(g['body'],{}).get('signed_rotation',0)*g['direction']>g['angle']
    raise ValueError('Unknown goal kind: '+kind)
