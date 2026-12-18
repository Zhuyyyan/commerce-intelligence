import sys
sys.dont_write_bytecode=True
import importlib
import streamlit as st
from config import HERE,PAGES,PRODUCT
from components.language import local_error
from components.ui import nav,header,html_block,research
from components.evidence import explorer
from services.engine_service import engine

st.set_page_config(page_title=PRODUCT,page_icon='📊',layout='wide',initial_sidebar_state='expanded')
html_block('<style>'+(HERE/'style.css').read_text(encoding='utf8')+'</style>')
page,key=nav()
try:
    with st.spinner('正在校验模型并加载分析数据…'):
        app_engine=engine(key)
    header(page,app_engine)
    if not research():
        from views.batch_intelligence import business
        business(app_engine,page)
    else:
        importlib.import_module('views.'+PAGES[page][1]).show(app_engine)
        explorer(app_engine,dict(zip(PAGES,['模型与工程特征对照','校准误差与区分能力','分群泛化','贝叶斯与经验决策','名额约束实验','全局特征贡献','预测概率复核']))[page])
    st.caption('历史研究演示 · 购买倾向不代表营销干预效果。会话统计时点和线上可靠性均需另行验证。')
except (FileNotFoundError,PermissionError):
    st.error('缺少研究文件或无法读取，请检查部署清单。')
except Exception as exc:
    st.error('未能完成操作。'+local_error(exc))
