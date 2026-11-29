# Nhạc nền Menly

## `menly_brfunk_final.mp3`
Funk Brazil / phonk không lời, 1:26, 130 BPM, Fa thăng thứ (F#m – D – E – C#).
Sáng tác mới, mọi âm thanh được tổng hợp bằng code (không dùng sample của người khác).

Bố cục: intro (0:00) → drop 1 (0:15) → break (0:44) → build (0:52) → drop 2 (0:59) → kết vang vọng, không hit (1:19).

## Tạo lại từ code
Cần Python 3 + numpy, và ffmpeg để xuất MP3.

```bash
cd music/src
python3 brfunk80.py menly_brfunk_80s_v4.wav   # thân bài (bản v4)
python3 endings.py                             # ghép đoạn kết C2 -> menly_brfunk_end_C2.wav
ffmpeg -i menly_brfunk_end_C2.wav -b:a 192k menly_brfunk_final.mp3
```
