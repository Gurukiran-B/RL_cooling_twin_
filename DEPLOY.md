# Deploying to Hugging Face Spaces (Streamlit SDK)

> **Visibility & permission warning:** A new Hugging Face Space is **public**
> unless you explicitly set its visibility to **Private** during creation.
> If this repository is part of academic/guided work, **obtain your guide's
> permission before making the code or Space public.**

## 1. Create the Space
1. Sign in to <https://huggingface.co/> and click **New Space**.
2. Choose a Space name (for example `rl-cooling-twin`).
3. Select **SDK: Streamlit**.
4. Select **Private** (recommended until your guide approves public release) or **Public**.
5. Click **Create Space**.

## 2. Create a Write Access Token
1. Go to **Settings -> Access Tokens** on Hugging Face.
2. Create a **Write** token (fine-grained: allow write access to your Space).
3. Copy the token and keep it secret — never commit it to the repository.

## 3. Add the Space as a Git Remote and Push
Run these commands locally from the repository root (replace `<HF_USER>` and `<SPACE_NAME>`):

```bash
git remote add hf https://huggingface.co/spaces/<HF_USER>/<SPACE_NAME>
git push hf main
```

When prompted for credentials:
- **Username:** `<HF_USER>`
- **Password:** your Hugging Face **Write** access token

> If you only want to deploy the dashboard cleanly without `academic_drafts.md`
> in earlier git history, consider a fresh orphan/squash export or history
> rewrite after deciding on that item in `docs/AUDIT.md`.

## 4. Verify Deployment
- Open `https://huggingface.co/spaces/<HF_USER>/<SPACE_NAME>`.
- Confirm the build completes using `README.md` metadata (`sdk: streamlit`, `python_version: "3.12"`, `app_file: visualization/dashboard.py`).
- Check the persistent disclaimer caption appears, the sidebar toggle works, and changing grid / load level updates the charts.
