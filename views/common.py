import streamlit as st


def how_it_works(text):
    with st.expander("How it works", expanded=False):
        st.markdown(text)
