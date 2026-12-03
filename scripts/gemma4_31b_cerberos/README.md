# Gemma 4 31B on Cerberos

Remote installation: `/home/tperezacle/gemma4_31b` on SSH alias `zopi`
(hostname `cerberos`). Uses the existing Ollama executable and persistent
`/home/tperezacle/.ollama/models` cache. Official local model:
[`gemma4:31b`](https://ollama.com/library/gemma4:31b).

Start an interactive session from your workstation:

```bash
ssh -t zopi '/home/tperezacle/gemma4_31b/run.sh'
```

The launcher requests one GPU, eight CPUs and 64 GiB RAM through Slurm for
two hours. It resolves the allocated GPU UUID, starts a private Ollama server
at `127.0.0.1:11436`, and opens `ollama run gemma4:31b`. `/bye` closes the
session and stops the owned server. Logs remain under the remote `logs/`.
The default context is 32,768 tokens, with one concurrent request.

To run the API server for up to 48 hours instead:

```bash
ssh zopi 'sbatch /home/tperezacle/gemma4_31b/serve.sbatch'
```

Inside Cerberos, clients must use `OLLAMA_HOST=127.0.0.1:11436`. Stop the
service with `scancel JOB_ID`. Neither launcher submits an experiment.
Only one instance can own port 11436; occupied-port checks refuse reuse.

At preparation time, Slurm reports Cerberos `IDLE+DRAIN` with reason
`Duplicate jobid`. GPU jobs require that scheduler condition to be resolved
by the cluster operator. Preparation does not change scheduler state.

Preparation receipts and a bounded CPU inference check are kept in the
remote installation; lightweight copies belong in
`runs/remote_benchmarks/cerberos/gemma4_31b_preparation_20260930/`.
Model weights stay on Cerberos. The preparation service is stopped after
download, and the check service is stopped after verification.
