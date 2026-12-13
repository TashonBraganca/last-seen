"""Minutes since midnight IST, 30 May 2026. Timetable and crowd are assumptions."""
from math import sin, cos, radians, degrees, asin
from functools import lru_cache

@lru_cache(None)
def altitude(t):
    # NOAA fractional-year approximation when Astral is unavailable.
    try:
        from astral import Observer
        from astral.sun import elevation
    except ImportError:
        g=2*3.14159265/365*(149+t/1440-.5)
        eq=229.18*(.000075+.001868*cos(g)-.032077*sin(g)-.014615*cos(2*g)-.040849*sin(2*g))
        d=.006918-.399912*cos(g)+.070257*sin(g)-.006758*cos(2*g)+.000907*sin(2*g)-.002697*cos(3*g)+.00148*sin(3*g)
        h=radians((t+eq+4*73.13-330)/4-180)
        a=radians(19.22)
        return degrees(asin(sin(a)*sin(d)+cos(a)*cos(d)*cos(h)))
    from datetime import datetime,timedelta,timezone
    return elevation(Observer(19.22,73.13),datetime(2026,5,30,tzinfo=timezone(timedelta(minutes=330)))+timedelta(minutes=t),False)


def city_state(t,camera):
    hour=(t%1440)/60
    sun=altitude(int(t))
    mode=camera['night_mode']
    light=('day' if sun>0 else 'dusk' if sun>=-6 else 'none' if mode=='none'
           else 'night_colour' if camera['lit_street'] or mode=='colour_lowlight' else 'infrared' if mode=='infrared' else 'none')
    a,b=camera['access_hours']
    return dict(light=light,reachable=a<=hour<b and camera['online'],
                crowd=2 if 7<=hour<10 or 17<=hour<20 else .5 if hour>=22 or hour<6 else 1,
                headway=headway(t))


def headway(t):
    h=t%1440/60
    return 0 if 1<=h<4 else 20 if h>=22 or h<6 else 6


def departure(t):
    while not headway(t) or t%headway(t):
        t+=1
    return t
