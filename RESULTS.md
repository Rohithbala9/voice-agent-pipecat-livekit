# Voice agent comparison: results and configuration

22 December 2026 · Rohith

## Result

**The median wait is 1.23 s on LiveKit and 1.40 s on Pipecat, from the caller’s last word to the agent’s first word.** Both use the default LLM, Claude Haiku 5.5; LiveKit uses its own turn detector and Pipecat uses Deepgram Flux. Speech-to-speech has the lowest median, 1.19 s.

Most of the wait is turn detection: being sure the caller has finished. On Pipecat with Haiku that takes about 0.94 s, and the first word follows 0.25 to 0.46 s later, across two runs.

**Platform pick: LiveKit.** With the same turn detector and LLM, the two platforms’ medians are 9 ms apart, so speed doesn’t decide it. LiveKit comes with the phone, media and call-dispatch parts ready-made. Pipecat suits an unusual call flow, because every step can be replaced.

## Comparison

Wait from the caller’s last word to the agent’s first word, in ms, on a US server with the same 20 US-accent clips.

| Setup | Median | Slowest 5% | Fastest – slowest | Callers cut off |
| --- | --- | --- | --- | --- |
| Speech-to-speech, Gemini 3.8 Live | 1,190 | 1,418 | 146 – 1,454 | 0 of 20 |
| LiveKit, own turn detector, Haiku 5.5 | 1,227 | 1,740 | 104 – 2,754 | 1 of 20 |
| Pipecat, Flux, Qwen 3.8 27B on Groq | 1,281 | 1,792 | 631 – 2,105 | 0 of 20 |
| Pipecat, Flux, Gemini 3.5 Flash-Lite | 1,368 | 1,841 | 402 – 2,202 | 0 of 20 |
| Pipecat, Flux, Haiku 5.5 | 1,400 | 1,708 | 430 – 1,755 | 0 of 20 |
| LiveKit, Flux, Haiku 5.5 | 1,409 | 1,819 | 658 – 1,841 | 0 of 20 |
| Pipecat, Flux, Gemini 3.8 Flash | 2,142 | 3,600 | 1,256 – 3,876 | 0 of 20 |

## Time per step

Same test, in ms, median / slowest 5%. The LLM starts before the turn is over, so the steps overlap and don’t add up to the wait. Speech-to-speech is a single model, so it has no steps to time.

| Setup | Turn over, from last word | LLM first word | Voice first audio | Turn over to first word heard |
| --- | --- | --- | --- | --- |
| LiveKit, own turn detector, Haiku 5.5 | 735 / 1,094 | 599 / 1,056 | 150 / 181 | 478 / 853 |
| Pipecat, Flux, Qwen 3.8 27B on Groq | 1,090 / 1,562 | 123 / 251 | 106 / 134 | 275 / 431 |
| Pipecat, Flux, Gemini 3.5 Flash-Lite | 1,022 / 1,356 | 517 / 776 | 127 / 138 | 394 / 600 |
| Pipecat, Flux, Haiku 5.5 | 939 / 1,370 | 568 / 685 | 105 / 132 | 252 / 538 |
| LiveKit, Flux, Haiku 5.5 | 1,052 / 1,410 | 542 / 635 | 145 / 184 | 394 / 620 |
| Pipecat, Flux, Gemini 3.8 Flash | 952 / 1,478 | 1,313 / 3,076 | 105 / 132 | 1,024 / 2,792 |

A faster LLM barely helps. Qwen’s first word comes 445 ms sooner than Haiku’s, but the caller’s wait was only 45 ms shorter at the median clip, because the LLM already works while Flux is still deciding.

## Configuration

Both platforms share these values unless the row names one.

| Setting | Value | Why |
| --- | --- | --- |
| Turn detection, Pipecat | Deepgram Flux (`flux-general-en`) | Judges words as well as sound, and signals early so the LLM can start |
| Turn detection, LiveKit | LiveKit’s audio detector v1 with Deepgram Nova-3; Flux as a switch | 207 ms faster than Flux at the median clip, at the cost of 1 cut-off in 20 |
| Flux early start | 0.3 confidence | Against 0.5, the median wait was 360 ms shorter with no new cut-offs; 4 more drafts thrown away |
| Flux turn over | 0.7 confidence | 0.5 is about 230 ms faster but doubled cut-offs, from 2 to 4 in 40 clips. 0.6 gained nothing on 23 Dec: median wait 1,412 ms against 1,414 ms, slowest 5% 2,027 ms against 1,839 ms, no cut-offs at either, 20 clips each |
| Flux timeout | 5 s | Longest silence allowed when Flux stays unsure |
| LiveKit silence length | 0.55 s, the default | How long the caller must be quiet before the detector's answer is used. 0.3 s ended turns sooner, but replies came no faster; see the silence test below |
| LiveKit `min_delay` | 0 s | The detector already waits; the 0.5 s default would add to it |
| Reply held until turn over | As text, not audio | A wasted draft then costs no voice request |
| LLM | Claude Haiku 5.5, effort low, thinking off, 1,024-token cap | Followed the booking rules in 21 of 21 replies, on the same conversations the prompt was tuned on; no daily cap |
| Other LLMs | Qwen 3.8 27B (reasoning off), Gemini 3.5 Flash-Lite (minimal), Gemini 3.8 Flash (low) | Can be switched on the demo page |
| Voice | Deepgram Aura-2 helena, 24 kHz | First word 210–290 ms sooner than andromeda |
| Quiet trimmer | Trim below -37 dB, keep 50 ms | First word 45–137 ms sooner without clipping it |
| Audio in | 16 kHz, 20 ms chunks | Small chunks, so Flux hears the last word sooner |
| Speech-to-speech | Gemini 3.8 Live, its default turn detection | One model replaces all three steps |
| Server | Google Cloud e2-medium, us-central1 | Close to US callers; about 800 ms faster than running from India |

**The ripple effect of eagerness.** Acting sooner saves time once, but if the caller wasn’t finished, the LLM answers half a sentence, talks over them, and the turn has to be redone. So the LLM starts early at 0.3, while the caller only hears the reply once Flux is 0.7 sure.

## How it was measured

- **Clock:** from the caller’s last word to the agent’s first word, both read off the call recording. Many vendors start at turn over instead, which leaves out turn detection.
- **Test:** 20 downloaded US-accent clips, one run per setup, on 22 Dec 2026, with a flight-booking prompt. Early start was 0.3 and turn over 0.7.
- **Repeat run:** Pipecat with Flux and Haiku was run again on 23 Dec 2026 with the same clips and settings. The median wait held, at 1,400 ms then 1,414 ms, but the median from turn over to first word went from 252 to 462 ms. The tables show the first run.
- **LiveKit silence test:** 0.3 s was run on 23 Dec 2026 with the same 20 clips and compared with the 0.55 s run of 22 Dec. With Haiku, the median turn over fell from 735 to 544 ms, but the median wait was 1,281 ms against 1,227 ms and the slowest 5% 2,442 ms against 1,740 ms, because the LLM wasn’t ready sooner. The agent cut in on 1 of 20 in both runs. With Qwen at 0.3 s it cut in on 3 of 20. That run is incomplete: 8 clips got no reply because of Groq's request limit, and the 9 replies timed had a median of 775 ms.
- **Nothing hidden:** in the comparison, no call failed, no slow reply was dropped, and no filler sounds were used. The one cut-off call has no wait to time, so that row covers 19 calls.
- **Small sample:** gaps under about 100 ms could be chance.
- **Not covered:** the clips are read-aloud sentences played on the server. Real calls have more pauses, and add an estimated 50–200 ms to reach the caller’s ear.
- **Settings tests:** apart from the LiveKit detector’s, the gains quoted under Configuration come from separate, earlier tests, some run from India. The early-start test used an older clock that read too low, so only its difference counts.
