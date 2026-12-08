<script setup lang="ts">
import { ref } from 'vue'

const q = ref('布洛芬怎么吃')
const loading = ref(false)
const data = ref<any>(null)

async function ask() {
  loading.value = true
  data.value = null
  try {
    const r = await fetch('http://127.0.0.1:8000/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q.value }),
    })
    data.value = await r.json()
  } catch (e) {
    data.value = { answer: '请求失败：' + e, queries: [], sources: [], latency_ms: 0 }
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div style="max-width: 760px; margin: 40px auto; font-family: system-ui">
    <h2>企业健康知识库助手</h2>

    <div style="display: flex; gap: 8px">
      <input v-model="q" style="flex: 1; padding: 8px" @keyup.enter="ask" />
      <button :disabled="loading" style="padding: 8px 16px" @click="ask">
        {{ loading ? '查询中…' : '提问' }}
      </button>
    </div>

    <p v-if="loading" style="color: #888">正在检索知识库 → 正在整理答案（约 6 秒）…</p>

    <div v-if="data" style="margin-top: 24px">
      <h3>回答</h3>
      <p style="white-space: pre-wrap; line-height: 1.7">{{ data.answer }}</p>

      <h3>AI 自己改写出的检索式</h3>
      <ul>
        <li v-for="(s, i) in data.queries" :key="i">{{ s }}</li>
      </ul>
      <h3>检索到的资料</h3>
      <ul>
        <li v-for="(s, i) in data.sources" :key="i">
          {{ s.source }} · {{ s.heading }}
          <span style="color: #aaa; font-size: 12px">{{ s.rerank.toFixed(3) }}</span>
        </li>
      </ul>


      <p style="color: #888; font-size: 13px">
        LLM 调用 {{ data.llm_calls }} + {{ data.judge_calls }} 次（回答 + 判断）·
        工具执行 {{ data.tool_calls }} 次 · 耗时 {{ data.latency_ms }} ms
      </p>

    </div>
  </div>
</template>
