# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
def interval_stats(intervals, start, end, *, gaps=False):
    """Input ordered by start. Sum includes overlap; union counts it once."""
    total=union=records=0;left=right=None;blank=[];cursor=start
    for a,b in intervals:
        a=max(start,a);b=min(end,b)
        if b<=a:continue
        total+=b-a;records+=1
        if right is None:
            left,right=a,b
            if gaps and a>cursor:blank.append(a-cursor)
        elif a<=right:right=max(right,b)
        else:
            union+=right-left
            if gaps:blank.append(a-right)
            left,right=a,b
    if right is not None:union+=right-left
    result=dict(union_ns=union,sum_ns=total,records=records)
    if gaps:
        cursor=right if right is not None else start
        if end>cursor:blank.append(end-cursor)
        result['blank_segments_ns']=distribution(blank)
    return result
