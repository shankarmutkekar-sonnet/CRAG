import streamlit as st

st.set_page_config(page_title="Adaptive CRAG", page_icon=":material/menu_book:", layout="wide")

pages = [
    st.Page("app_pages/chat.py", title="Ask the papers", icon=":material/chat:", default=True),
    st.Page("app_pages/benchmark.py", title="Benchmark", icon=":material/bar_chart:"),
]
st.navigation(pages).run()
