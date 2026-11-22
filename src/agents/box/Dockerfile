# Audit box: the only environment where LLM auditors run (see docs/PROTOCOL.md).
# Build it from this folder only, so no other repository file enters the image:
#   docker build -t wsp-audit-box src/agents/box
# The image holds Python 3 with NumPy, Claude Code and the two box scripts. It has
# no sudo, no project files and no credentials; the login token is passed at run time.
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-numpy curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# uid 1000 matches the usual first user on Linux hosts, so the mounted run folder is writable.
RUN userdel --remove ubuntu && useradd --create-home --uid 1000 --shell /bin/bash auditor

COPY env_check.sh run_agent.sh /opt/audit/
RUN sed -i 's/\r$//' /opt/audit/*.sh && chmod 755 /opt/audit/*.sh

USER auditor
ARG CLAUDE_CODE_VERSION=latest
RUN curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_CODE_VERSION"
ENV PATH="/home/auditor/.local/bin:${PATH}"
WORKDIR /home/auditor/run
