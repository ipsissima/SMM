# Zenodo deposition — SMM-I dataset

The software release [v2026.12.1-rc.1](https://github.com/ipsissima/SMM/releases/tag/v2026.12.1-rc.1) is pinned to commit 83db1ffc44e5be98ebfa66ac4b9bc19efc382f6b. The raw numerical archive comprises 38 original assets, 1,463,801,977 bytes, already checksum-staged. The new workflow adds a selected SMM-I source export, dataset guide and two checksum/manifest files, for 42 total files. The separate author-review manuscript is not uploaded; SMM-II and historical EEG source trees are excluded from the new export. Existing archival source snapshots are labelled.

## Published dataset

**Version 1.0 is published:** [10.5281/zenodo.24729584](https://doi.org/10.5281/zenodo.24729584). The author published the draft on 1 December 2026 after selecting public visibility and the data/software licenses. [Upload run 46732797473](https://github.com/ipsissima/SMM/actions/runs/46732797473) verified all 42 files; [public verification run 46736038168](https://github.com/ipsissima/SMM/actions/runs/46736038168) confirmed the full public inventory, sizes, checksums, open access and DataCite DOI state `findable`. No new deposit is needed. The following instructions document the historical preparation procedure; do not rerun it against the published record.

## One-time secure setup (archival procedure)

1. Sign in at [Zenodo Applications](https://zenodo.org/account/settings/applications/) and create a personal access token with **deposit:write** only. The draft uploader does not need deposit:actions.
2. In [SMM GitHub Actions secrets](https://github.com/ipsissima/SMM/settings/secrets/actions), create a repository secret named **ZENODO_TOKEN**, pasting the token there. Never paste the token into chat, issues, code, or workflow input fields.
3. Open [Prepare verified SMM-I Zenodo draft](https://github.com/ipsissima/SMM/actions/workflows/zenodo-draft.yml) and use **Run workflow** on main. Leave draft_id blank for the initial run. The workflow prepares the files on its runner and streams them directly to Zenodo. It does not publish.

The manual deposition job requests GitHub contents:write because GitHub restricts access to unpublished draft releases to identities with push access. It uses this permission only to retrieve and verify the frozen draft assets; it does not modify or publish the release. Checkout does not persist credentials. The Zenodo token is used only in the credential-presence and upload steps. It refuses non-Zenodo API URLs, unrelated drafts and conflicting remote files. Retry an interrupted upload with the same workflow; already verified files are skipped. The exact draft ID is printed as soon as the draft is found or created. If multiple matching drafts exist, provide the exact existing ID to resume that draft. Never create a second dataset simply because a request was interrupted.

## Author review and publication

Open the draft linked in the workflow summary or [Zenodo uploads](https://zenodo.org/me/uploads). Metadata is prefilled as a Dataset, with your name and UAB affiliation, keywords, linked software release and reserved DOI. The draft is deliberately restricted and no final dataset license is assigned. Review content, creator information, publication date, funding if applicable, and rights. Recommended: public file visibility and CC BY 4.0 for original numerical data; retain MIT for original software and original rights for third-party inputs. Zenodo's UI supports mixed licenses. Only choose licenses you have authority to grant. The workflow never invokes the publish action.

Verify that the draft contains 42 files and all transfers passed. In Zenodo select approved licenses and public visibility, then publish. After publication verify the version DOI resolves to this exact record, the public file list/checksums match the deposit manifest, and the final author-approved article cites that version DOI. Do not use the concept DOI or an unregistered reserved DOI as proof of publication.

After successful verification remove the GitHub secret and revoke the temporary Zenodo access token. The DOI and public data remain available.

## Status

Published and publicly verified. The original software release tag and pinned source commit are unchanged. The bulk GitHub draft remains staged for preservation. The current final manuscript stays separate and should cite the registered version DOI. The temporary Zenodo credential is no longer needed. The public verification workflow uses no secrets.

Official API: https://developers.zenodo.org/
Official deposit guidance: https://help.zenodo.org/docs/deposit/
