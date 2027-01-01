# Project rules

Read `docs/PLAN.md` first.

- Start every project update with the percent finished and the current roadmap phase. Count a phase only when its "finished when" check passes.
- Use short, plain English. Explain each part as it is built.
- Never write a number that was not measured. Mark targets and estimates clearly.
- Ask before large downloads, long training runs, or publishing anything new.
- Keep the old `semantic-costmap-cv-model` repo, its models and its data unchanged.
- Never commit data, model weights, tokens or personal notes. This repo is public.
- Choose models and settings on validation data. Use the test set only for final scores.
- Speed tests: laptop plugged in, fixed thread count, same frames, no agents or other heavy work running.
- Do not add fine-tuned models, LiDAR as model input, or a C++ rewrite. ROS 2 comes last.
- Call it "soft real-time" and "live-paced replay". It has not run on a vehicle.
