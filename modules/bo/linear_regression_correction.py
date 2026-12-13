import numpy as np

def correction_linear_regression(X,
                                 beta_0,
                                 beta_1,
                                 beta_2,
                                 beta_3,
                                 beta_4):
    (length,ff_speed,ff_tt,gt)=X

    return beta_0+beta_1*length+beta_2*ff_speed+beta_3*ff_tt+beta_4*gt

