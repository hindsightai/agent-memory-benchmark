# The one Hermes agent every AMB benchmark runs (coding, DolphinBench, CL-Bench). One run = one fresh
# container: the agent sees only what the harness copies in for that run, never the benchmark's tests,
# answers, other runs or the host. Auth and Hindsight settings arrive at run time; none are baked in.
#
#   docker build -t amb-hermes agents/hermes
#
# Pins: Hermes at an exact commit (>= 0.21.4, needed by the Hindsight plugin 2.0.0), synced from its own
# lock file. The Hindsight plugin 2.0.0 is taken from the pinned DolphinBench fork (upstream 2.0.0 plus
# one guard: DOLPHINBENCH_HINDSIGHT_READ_ONLY=1 makes its retain tool a no-op, so a read-only bank stays
# unchanged), kept at /opt/hindsight-plugin; the runner installs it into a run's profile (as a user does).
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates ripgrep sqlite3 \
    && rm -rf /var/lib/apt/lists/*
# Pythons uv downloads go to /opt/python, not root's home, so the unprivileged agent can run them.
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=automatic UV_PYTHON_INSTALL_DIR=/opt/python

ARG HERMES_SHA=fa4ed19da3468434d00d4bbc216f0790d57ea40c
RUN git clone --filter=blob:none https://github.com/NousResearch/hermes-agent /opt/hermes \
    && git -C /opt/hermes checkout -q ${HERMES_SHA} \
    && cd /opt/hermes && uv sync -q --frozen --no-dev --extra mcp --python 3.14 \
    && uv pip install -q --python /opt/hermes/.venv/bin/python "hindsight-client>=0.10.1,<2" "anthropic==0.125.0"
ENV PATH=/opt/hermes/.venv/bin:$PATH

ARG DOLPHINBENCH_SHA=8143c45d44f055c0725070415e0e1fcbf9345c5c
RUN git clone --filter=blob:none https://github.com/nicoloboschi/dolphinbench /tmp/db \
    && git -C /tmp/db checkout -q ${DOLPHINBENCH_SHA} \
    && cp -r /tmp/db/tools/hindsight-plugin-2.0.0 /opt/hindsight-plugin \
    && rm -rf /tmp/db

# Python for MCP app servers a benchmark copies in (DolphinBench's simulated apps pin these).
RUN uv venv -q --python 3.11 /opt/apps-venv \
    && uv pip install -q --python /opt/apps-venv/bin/python "mcp==1.29.0" "pyyaml==6.0.3"

# The agent runs as an unprivileged user (Hermes also refuses to run its gateway as root): it can write
# only its own home, where the runner puts the profile, the run's files and the working directory.
RUN useradd -m -u 1000 agent && mkdir -p /home/agent/work && chown -R agent /home/agent
USER agent
ENV HOME=/home/agent
WORKDIR /home/agent/work
CMD ["sleep", "infinity"]
