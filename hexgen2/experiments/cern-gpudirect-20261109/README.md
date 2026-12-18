# CERN GPUDirect pilot

The OpenLLaMA-13B protocol compares HexGen and HexGen-2 on one A40 and two A30s. Each arm consumes the same 24-request queue. The protocol files pin the workload inputs and placement.

- [original13b/](original13b/) contains the 155 source files from the measured deployment. The deployed manifest has SHA-256 `44498806b4ca7b428d14d8fac7e8b34ff270af14a73f5c762eb1d84361984662`. The model checkpoint is `openlm-research/open_llama_13b` at `b6d7fde8392250730d24cc2fcfa3b7e5f9a03ce8`.
- [controller/](controller/) preserves the executed pilot scripts and GPUDirect launcher. They still depend on FABRIC provisioning, staging, and benchmark helpers from the original campaign workspace. A fresh GPU rerun from this repository requires porting those helpers and providing a new FABRIC reservation and prepared model weights.
