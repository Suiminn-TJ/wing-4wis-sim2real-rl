"""Public observation used by the planner contract tests."""
import numpy as np


def example():
    x=np.zeros(100,np.float32)
    x[:4]=(-.9,.9,.9,-.9)
    x[4:8]=1.-np.abs(x[:4])
    x[16]=x[19]=x[31]=x[32]=x[51]=1.
    x[28:30]=(.30,.07);x[43:51]=.3
    return x
