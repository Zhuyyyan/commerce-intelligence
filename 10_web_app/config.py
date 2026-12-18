import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NINE = ROOT/'09_decision_engine'
if str(NINE) not in sys.path:
    sys.path.insert(0, str(NINE))
from commerce_intelligence.config import CFG, DEFAULT, MODELS
from commerce_intelligence.schemas import EXTRA, COUNTS, CODES
from commerce_intelligence import Engine
PRODUCT = 'Commerce Intelligence — ML Decision Engine'
SUBTITLE = '面向电商用户增长场景的购买意向预测与运营决策支持系统。'
PAGES = {
    '经营总览': ('space_dashboard','overview'),
    '单条访客分析': ('person_search','session_prediction'),
    '批量访客筛选': ('table_view','batch_intelligence'),
    '运营策略模拟': ('tune','decision_laboratory'),
    '触达资源分配': ('layers','resource_allocation'),
    '预测解释与可信度': ('verified','model_reliability'),
    '数据与实验档案': ('folder_open','archive')
}
LABELS = {'base_no_pv':'基础版 · 不含页面价值','engineered_no_pv':'增强版 · 不含页面价值',
          'base':'基础版 · 研究基准','engineered':'增强版 · 研究基准'}
# Keep the strings used in the original service layer intact.
RULES = {'default':'Default','f1':'F1 Optimized','f2':'F2 Optimized','empirical':'Empirical Cost',
         'bayes':'Bayesian Decision','display':'仅展示概率'}
