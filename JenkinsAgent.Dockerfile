FROM jenkins/inbound-agent:latest-jdk21

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip \
      docker-cli git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

USER jenkins
