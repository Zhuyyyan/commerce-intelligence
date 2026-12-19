from .config import ROOT,read


def lookup(info):
    sources={'importance':'results/06_shap_global_importance','engineering':'results/06_feature_contribution',
             'calibration':'08_reliability/08_calibration_results','subgroups':'08_reliability/08_subgroup_results',
             'stability':'08_reliability/08_threshold_stability'}
    response={'notice':info['known_limitations'],'scope':'Historical evaluation only'}
    for k,path in sources.items():
        df=read(ROOT/(path+'.csv'))
        response[k]=df[df.Scheme==info['scheme']].to_dict('records')
    return response
