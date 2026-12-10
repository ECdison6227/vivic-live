# GPT 审查（v0，gpt-6.2-astra xhigh）处理记录

原文：`docs/review-v0-gpt.md`

## 采纳并修复

| # | 问题 | 修复 |
|---|---|---|
| H1 | 畸形请求目标让进程崩溃 | `target()` 安全解析，返回 400 |
| H2 | TTS 提前失败未处理 / 失败记成成功 | TTS 任务创建即挂 catch，失败中止整轮并以 failed/interrupted 结束 |
| H3 | response.ended 早于实际播完 | 末包发出即 audio.done，进入 draining，等 playback.completed（或超时）才 ended |
| H4 | 打断时“已听文本”多算 | 未合成完的句子按字数估时长；chunk 回执按 id 去重；playback.stopped 的 played_audio_ms 回写历史 |
| H5 | 迟到工具结果绑错 input_turn | 每个调用/委派保存原始 input_turn，续答沿用 |
| H6 | 续答调度重入与漏调度 | 单一 drain 定时器；新用户发言清空待续答；打断后、用户停说后都会重新调度 |
| H7 | 截断/畸形工具调用被下发、悬空 tool_calls | 识别 finish_reason/[DONE]；参数必须是 JSON 对象；每个调用都有 tool 回复 |
| H8 | 跨轮工具结果被提升为 system | 结果始终写回原 tool 消息；只追加我们自己写的中性提示；提示词声明工具内容是数据 |
| H9 | 无背压 | ASR 握手 5 s 超时、待发缓冲上限、上游积压丢弃；下行 2 MB 高水位断开慢客户端；上行速率预算 |
| H10 | 本机免密 + 无 Origin 校验 | 浏览器 Origin 必须同源或在 LIVE_ALLOWED_ORIGINS |
| M1 | sync 批次未等齐 | 按批次等待全部结果或 120 s 超时 |
| M2 | append 重试重复生效、终态可改写 | event_id + 载荷哈希去重（最近 256）、event_id_conflict、delegation_terminal |
| M3 | 首轮前的 commentary 被裁掉 | 裁剪只避开孤立 tool 消息，不再要求以 user 开头 |
| M4 | thinking 阶段用户已开口，TTS 仍盖过去 | 首包时若用户在说话立即 hold |
| M5 | 回声参考过宽吞掉“等一下” | 回声参考只取最近实际播放附近的文本；停止词优先（除非正是刚播的内容） |
| M6 | 播放中改采样率 | 采样率按 run 固定，下一轮生效；audio.context 带 duration_ms |
| M7 | 工具调用等 TTS 合成完才下发 | LLM 结束即入史并下发 |
| M8 | ASR 重连丢音频 | 保留最近 2 s 音频，说话中重连时补发；连续失败计数与退避 |
| M9 | 容量控制 | 历史上限、facts 上限、异步任务 128/并发 4、委派 32 |
| M10 | [DONE] 后仍等 EOF、无空闲超时 | 收到 [DONE] 即停；LLM 20 s / TTS 10 s 空闲超时 |
| M12 | 探针凭据按子串选择 | 按精确 origin 绑定，非回环禁止明文 |
| L1 | 工具事件 data.type 错、output_index 错 | 事件与输出项分开构造，按实际位置编号 |
| L2 | 配置先写后校验 | 先完整校验再提交；指令按码点计长 |
| L3 | 测试台快速重拨串线 | 每通电话独立 socket 与回调代次 |
| L4 | 探针跳过关键步骤也返回成功 | 关键事件缺失返回非零 |

## 未在本服务修复

- **M11（Core 侧）**：Vivic Core `voice-relay.ts` 对普通 `async_effect` 超时后先回传“仍在办理”作为唯一 output，之后的真实结果被 `(!reportedPending || delegated)` 抑制。这是 Core 的中继逻辑，需要在 Core 里修（长任务改走 delegation 通道，或保留最终 output）。

## 回归测试

`test/session.test.ts` 7 项，覆盖 H2–H8、M2 的复现场景。
