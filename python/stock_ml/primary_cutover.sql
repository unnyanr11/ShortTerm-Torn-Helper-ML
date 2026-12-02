-- Original Torn-Helper database ONLY.
-- All stock collection, prediction, calibration, archive and paper-trading jobs
-- now belong to the dedicated short-term, long-term and stock-central backends.
-- Do not run or re-enable any stock-specific cron job in the main project.
select cron.alter_job(jobid,active:=false)
from cron.job
where jobname ilike '%stock%';

-- Verification: every returned stock job must be inactive.
select jobname,active
from cron.job
where jobname ilike '%stock%'
order by jobname;
