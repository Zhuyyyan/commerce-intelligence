from .cost_optimizer import bayesian, empirical


def threshold(info,policy,probability_type,c_fp,c_fn):
    if probability_type not in ('raw','platt','isotonic'):
        raise ValueError('Unknown probability type')
    if policy=='display':
        return None
    if policy=='bayes':
        return bayesian(c_fp,c_fn)
    if probability_type!='raw':
        raise ValueError('Historical thresholds require raw probability')
    if policy=='empirical':
        return empirical(info['oof_grid'],c_fp,c_fn)
    keys={'default':'default_threshold','f1':'F1_threshold','f2':'F2_threshold'}
    if policy not in keys:
        raise ValueError('Invalid decision policy')
    return info[keys[policy]]
