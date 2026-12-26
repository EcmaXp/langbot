#!/usr/bin/env bash
kubectl --context sigsrv-t1 -n langbot apply -f langbot-serviceaccount.yaml
kubectl --context sigsrv-t1 -n langbot apply -f langbot-policy.yaml
kubectl --context sigsrv-t1 -n langbot apply -f langbot-claude-opus.yaml
kubectl --context sigsrv-t1 -n langbot apply -f langbot-gemini-flash.yaml
kubectl --context sigsrv-t1 -n langbot apply -f langbot-openai-gpt.yaml
./restart-langbot.sh
