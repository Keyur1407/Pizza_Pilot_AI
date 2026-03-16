from __future__ import annotations

import os
import uuid

import requests
import streamlit as st


def get_api_url() -> str:
    secrets = getattr(st, "secrets", {})
    if "API_URL" in secrets:
        return str(secrets["API_URL"])
    return os.getenv("API_URL", "http://localhost:8000/chat")


API_URL = get_api_url()

st.set_page_config(page_title="Pizza Agent UI", page_icon=":pizza:", layout="centered")
st.title("Pizza Ordering AI Agent")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "cart" not in st.session_state:
    st.session_state.cart = []
if "total_price" not in st.session_state:
    st.session_state.total_price = 0.0

session_id = st.text_input("Session ID", value=st.session_state.session_id)
st.session_state.session_id = session_id

for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(content)

user_message = st.chat_input("Type your pizza request...")
if user_message:
    st.session_state.chat_history.append(("user", user_message))

    try:
        response = requests.post(
            API_URL,
            json={"session_id": st.session_state.session_id, "message": user_message},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()

        assistant_message = payload.get("response", "")
        st.session_state.chat_history.append(("assistant", assistant_message))
        st.session_state.cart = payload.get("cart", [])
        st.session_state.total_price = float(payload.get("total_price", 0.0))

        st.rerun()
    except Exception as exc:
        st.session_state.chat_history.append(("assistant", f"API error: {exc}"))
        st.rerun()

st.subheader("Cart")
if not st.session_state.cart:
    st.caption("Cart is empty")
else:
    for idx, item in enumerate(st.session_state.cart):
        toppings = ", ".join(item.get("toppings", [])) or "no extra toppings"
        st.write(
            f"{idx}. {item.get('size')} {item.get('pizza_name')} ({item.get('crust')} crust) | "
            f"toppings: {toppings} | ${item.get('total_price', 0.0):.2f}"
        )

st.metric("Total", f"${st.session_state.total_price:.2f}")
