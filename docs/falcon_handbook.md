# Project Falcon – Team Handbook

Project Falcon is a fictional internal tool for tracking warehouse robot maintenance.
This handbook covers how the Falcon team works day to day.

## On-call

The on-call rotation is weekly and starts every Monday at 10:00. The primary on-call
must acknowledge pages within 15 minutes. If the primary does not respond, the page
escalates to the secondary after 30 minutes. Each engineer is on call roughly once
every six weeks. On-call engineers receive one extra day off for every week on call,
which must be taken within the following month.

During on-call, keep your laptop with you and stay within reach of a stable internet
connection. Hand-over happens in a 20-minute meeting where the outgoing on-call walks
through open tickets and anything unusual from the week.

## Deployments

Deployments happen Tuesday and Thursday only. Friday deployments are not allowed,
and neither are deployments on the day before a public holiday. Every deployment needs
one approval from a teammate who did not write the change. Large database migrations
need two approvals, one of which must come from the tech lead.

If a deployment causes an alarm, roll back first and investigate after. The rollback
command is `falcon deploy --rollback`, which restores the previous build in about
four minutes.

## Tech stack

The backend is written in Python using FastAPI. Data lives in PostgreSQL 16, with
Redis used as a cache for robot status. The frontend is React with TypeScript.
Robot telemetry arrives through an MQTT broker and is stored for 90 days.

## Meetings

Stand-up is at 09:30 every weekday and lasts at most 15 minutes. Sprint planning
happens every second Wednesday. The team retrospective is held on the last Friday
of each sprint, and it is the one meeting where laptops stay closed.
