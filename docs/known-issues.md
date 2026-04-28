# 已知未解决问题

记录哪些功能跑通了但**还没达到可用状态**，避免误把"骨架完成"当成"问题解决"。

---

## 1. 说话人分离 — 准确度不达标 ⚠️

**状态**：CAM++ ONNX backend 落地，OnlineDiarizer 在线聚类、observation-end remap、user_rename 全部接通。**但在真实会议场景下错误率仍高**。

**典型故障**：
- 同一个人在不同片段被打成不同 `spk_*` ID（声学条件变化时 cosine 距离飘）
- 多人说话时 prov_* 编号会一直增长（recluster 没把同人合并干净）
- 长会议中后期 `spk_8` 可能突然跳到 `spk_50+`，编号断层

**疑似原因**（待验证）：
- `delta_new=0.4` 阈值在低 SNR / 多人场景下偏松
- 观察期 `observation_sec=60` 后才合并 prov_→spk_ 的策略，对会议早期切换说话人不友好
- CAM++ 在子段（1.5s @ step 0.75s）粒度下嵌入波动大；可能要换成 utt 级别 + 加权平均

**怎么修**：先做诊断 — 拿一段已知 4 人对话录音，dump 每个 utt 的 CAM++ 嵌入向量做 t-SNE，看是不是声学层面就分不开。如果分得开但聚类参数差，调阈值；如果分不开，得换 embedder（ECAPA-TDNN / 3D-Speaker）。

---

## 2. UI 闪烁 — 缓解但未彻底消除 ⚠️

**状态**：左侧转写面板做了 keyed diff render，bubble DOM 复用，把"每事件全列重建 + fadeInUp 再触发"这个最严重的 case 干掉了。**但仍能观察到偶发闪烁**，尤其是：
- 多个事件密集到达时（partial + final + speaker_remap 同 tick）
- 滚动到底部时 scrollTop 调整带来的视觉跳动
- 切 tab 后回到转写面板的首帧

**疑似原因**：
- rAF 批合并仍有 1 帧延迟，复杂 DOM 树重排可见
- partial 文本变化时整段 textContent 替换会触发整段重新布局，长 bubble 可见闪
- 浏览器对 `el.replaceChildren()` 在容器有 scroll 时的优化不一致

**怎么修**：
- 进一步细粒度更新（只改文本节点而非整段 textContent）
- partial 文本动画过渡，而不是直接 `textContent =`
- 考虑用 CSS `contain: layout` / `will-change: transform` 减少 reflow 范围

---

## 编辑约定

修复完上面任一项时，**把对应小节移到 `docs/troubleshooting-segmentation-and-speakers.md`** 或者别的更适合的文档，并在 commit message 里明确标 "fix:"。这份文件应该越来越短，不该越来越长。
