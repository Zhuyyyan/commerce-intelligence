from config import NINE,ROOT
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def history():
    split=pd.read_csv(ROOT/'results/03_split_summary.csv')
    scores=pd.read_csv(ROOT/'results/04_model_comparison.csv')
    scores=scores[scores.Selected].set_index('Scheme')
    top=pd.read_csv(NINE/'results/09_topk_evaluation.csv')
    return split,scores,top


@st.cache_data(show_spinner=False)
def calibration(scheme):
    data=pd.read_csv(ROOT/'08_reliability/08_calibration_bins.csv')
    return data[data.Scheme==scheme]
