"""Output-preserving speedups for HERMES evaluation on regular video files.

1. video_qa/base.py: decord decodes with automatic threading instead of one thread.
   The decoded frames are the same (checked by checksum on an OVO-Bench video:
   86 s -> 36 s to decode).
2. video_qa/hermes_vqa.py: when every question of a video has an end_time, decode
   only up to the last end_time plus two sampling steps. The clip starts at frame 0
   and uses the same sampling step, so the sampled frames are an exact prefix of the
   full-video frames, and the prefix covers every frame HERMES encodes
   (ceil(end_time * sample_fps) frames). HERMES therefore sees identical inputs.
Usage: python tools/speed_patch.py /path/to/HERMES
"""
import os
import sys

root = sys.argv[1]

base = os.path.join(root, "video_qa/base.py")
s = open(base).read()
s = s.replace("VideoReader(video_path, num_threads=1)", "VideoReader(video_path, num_threads=0)")
open(base, "w").write(s)

vqa = os.path.join(root, "video_qa/hermes_vqa.py")
s = open(vqa).read()
old = ("            video = self.load_video(video_path, clip=clip)\n"
       "            video_tensor = torch.from_numpy(video)\n\n        self.qa_model.clear_cache()")
new = ("            if clip is None and all('end_time' in c for c in video_sample['conversations']):\n"
       "                # decode only what will be encoded; extra 2/sample_fps s keeps the last needed frame\n"
       "                clip = [0, max(c['end_time'] for c in video_sample['conversations']) + 2.0 / self.sample_fps]\n"
       + old)
if "decode only what will be encoded" not in s:
    assert s.count(old) == 1, "hermes_vqa.py layout changed; patch not applied"
    s = s.replace(old, new)
    open(vqa, "w").write(s)
print("speed patch applied")
