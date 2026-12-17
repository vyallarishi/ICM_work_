# job_transfer

Files for moving jobs to other clusters. Clone this branch only, then run the setup on a login node:

    git clone --depth 1 --single-branch -b job-transfer <repo address> job_transfer_repo
    bash job_transfer_repo/job_transfer/setup.sh fir        # or: narval

`fir/` holds the NLLB 2x2 (data, two finished adapters, job scripts); `narval/` holds the language-count pilot. Both are split archives; `setup.sh` joins, unpacks and checks them.
