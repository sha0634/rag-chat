# Northwind Labs – Security Incident Runbook

A fictional runbook for handling security incidents.

## Severity levels

- **SEV-1**: customer data exposed or production fully down. Page the incident
  commander immediately, day or night. Executive update every 30 minutes.
- **SEV-2**: a security control is broken or a production system is degraded.
  Respond within 1 hour during working hours, 4 hours outside them.
- **SEV-3**: a suspicious event with no confirmed impact. Respond within
  2 working days.

## First steps for any incident

1. Do not delete anything. Logs and disk images are evidence.
2. Open an incident ticket in the INC queue and set the severity.
3. Join the incident channel; its name is the ticket number, e.g. #inc-2291.
4. Name an incident commander. The commander makes decisions; everyone else
   reports to them.

## Leaked credentials

If an access key, password or token is leaked (for example pushed to a public
repository), rotate it first and investigate second. Rotation must happen within
15 minutes of discovery for SEV-1. After rotation, search the audit logs for any
use of the leaked credential in the previous 90 days.

## Phishing

Employees who receive a suspicious email should use the "Report phishing" button
and must not forward the email to colleagues. If someone already entered their
password on a phishing page, treat it as a leaked credential and reset the
password and all active sessions.

## After the incident

A written post-incident review is due within 5 working days for SEV-1 and SEV-2.
Reviews are blameless: they focus on what failed in the system, not on who made a
mistake. Action items from the review are tracked in the INC queue with a due date.
