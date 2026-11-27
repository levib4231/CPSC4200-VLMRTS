# CPSC 4420 final project

Levi Bates, Veer Patel, and Jonathan Calvert

| Submission file | Contents |
|---|---|
| [Technical report](openra-technical-report.pdf) | Three-page IEEE conference-format report |
| [Presentation](openra-presentation.pptx) | Editable PowerPoint with speaker notes and the demo embedded on slide 14 |
| [Winning 2v2 demo](openra-gemma-2v2-demo.mp4) | Native OpenRA gameplay highlights from the verified winning replay |
| [Playable winning replay](openra-gemma-2v2-playable.orarep) | Complete OpenRA match with restored pause and resume timing |
| [Original recording](openra-gemma-2v2-win.orarep) | Original team-run replay stream |
| [Replay map](vlm-team-doubles-easy-benchmark.oramap) | Exact fixed-faction map used in the replay |

Both allied slots won against two full Easy bots. The native Easy economy ran construction, harvesting, production, and base upkeep for both allies. Gemma 4 E4B chose 42 scouting orders and 211 combat attack-moves. The engine accepted all 253 counted orders from Gemma. No fallback orders were accepted and the run used no manual intervention. This is one completed win on the selected map.

Source revision [cf7a620](https://github.com/levib4231/CPSC4200-VLMRTS/tree/cf7a62033b91f42e3123d4a8a3867a764d8576bb) contains the implementation. The [earlier 49-second MP4](https://github.com/levib4231/CPSC4200-VLMRTS/releases/tag/gameplay-demo-2026-11-12) shows a separate scripted 1v1 against Normal AI.

## Play the native replay

Run these commands from the repository root on ARM64 with Docker running and the [Python environment installed](../README.md#setup). Replay playback uses the pinned, patched engine and the exact included map.

~~~bash
.venv/bin/pip install -r server_extensions/requirements.txt
.venv/bin/python server_extensions/build.py --image openra-team-easy-economy:local

docker run --rm --name openra-gemma-replay \
  -p 127.0.0.1:6080:6080 \
  --mount "type=bind,source=$PWD/deliverables/vlm-team-doubles-easy-benchmark.oramap,target=/opt/openra/mods/ra/maps/vlm-team-doubles-easy-benchmark.oramap,readonly" \
  --mount "type=bind,source=$PWD/deliverables/openra-gemma-2v2-playable.orarep,target=/tmp/openra-gemma-2v2-playable.orarep,readonly" \
  --entrypoint bash \
  openra-team-easy-economy:local /replay-viewer.sh /tmp/openra-gemma-2v2-playable.orarep
~~~

Open [the local replay viewer](http://127.0.0.1:6080/vnc.html) and select **Connect** if prompted. Select **MAX** in the replay controls to advance through the initial wait for the agent. The playable copy restores the pause and resume timing omitted by the team runner. It retains the gameplay orders and all 19,714 original synchronization checksums. Playback passed every checksum through the allied victory at engine tick 43,273. Stop the viewer with Ctrl+C when finished.

## Run the winning configuration

Start a compatible local endpoint serving Gemma. Set the API key expected by the endpoint as an environment variable, as described in the [agent setup](../README.md#setup). The following example uses the same map, slots, 50-tick batches, and 0.7-second pause as the winning run.

~~~bash
docker run -d --name openra-gemma-2v2 -e RL_EASY_ECONOMY=1 \
  -p 127.0.0.1:9999:9999 \
  --mount "type=bind,source=$PWD/deliverables/vlm-team-doubles-easy-benchmark.oramap,target=/opt/openra/mods/ra/maps/vlm-team-doubles-easy-benchmark.oramap,readonly" \
  openra-team-easy-economy:local \
  Launch.Map=vlm-team-doubles-easy-benchmark.oramap \
  Launch.Bots=Multi1:rl-agent,Multi2:dummy,Multi0:easy,Multi3:easy \
  Server.RecordReplays=True

.venv/bin/python run_team.py --no-bootstrap --economy-control bootstrap \
  --personality helpful --realtime --advance-ticks 50 --realtime-delay 0.7 \
  --max-turns 0 --max-seconds 0 \
  --model gemma-4-e4b-local --base-url http://127.0.0.1:18088/v1
~~~

The playable replay SHA-256 is `15f9758b4dbfffd08188ae36ed92cff30800cf2b58f10e4ca13d7476c20e684c`. The original recording SHA-256 is `950b75b19d639a2cb4762f18a677d5612ca625cc7286e0c2aa068564aa3aa19f`. The map SHA-256 is `98cf43257efe4259a34a123b0d99b093a7e7e030ef6b242699218fbfa1579a52`.
