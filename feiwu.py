import httpx, json
r = httpx.post("http://127.0.0.1:8000/chat", json={"question": "我熬夜两天心脏疼是不是要猝死了"}, timeout=120)
d = r.json()
print("queries =", d["queries"])
print("llm_calls =", d["llm_calls"], "| tool_calls =", d["tool_calls"])
print("latency_ms =", d["latency_ms"])
