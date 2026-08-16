# Branch audit

The starting repository had exactly one public branch, main. It did not
contain orx/*, master, or other generated experiment branches, so no branch
rename or deletion was required.

| Final branch | Historical branch | Contents and role |
|---|---|---|
| main | main | Complete publication surface: independent NumPy implementation, raw CSV/PNG evidence, pinned paper materials, claim ledger, source/environment audit, citation, and verifier |

main is intentionally the complete union because there were no separate
historical lines to preserve. The authoritative branch-to-evidence map is
therefore simple: all committed outputs and documentation are on main, and
verify_final.py checks the local branch names before publication.

Expected public branch set: exactly main. No legacy orx/* or duplicate
default branch should remain.
