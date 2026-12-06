# Publish CardioLens on GitHub and Streamlit Community Cloud

CardioLens uses synthetic data, and the included models are **educational demonstrations**, not clinical diagnostic devices. Keep this warning and the source credit in the published project.

## 1. Create the GitHub repository

1. Sign in at https://github.com/new and create a **public** repository named `cardiolens` (or `cardiolens-ml`).
2. Do **not** initialize with a README or .gitignore; the downloaded project already includes these files.
3. Extract the CardioLens ZIP, then open a terminal **inside the extracted `cardiolens` directory**.
4. Run the commands below, replacing `YOUR_GITHUB_USERNAME` with your actual GitHub username. GitHub may prompt you to authenticate.

```bash
git init
git add .
git commit -m "Initial release: CardioLens synthetic heart disease ML explorer"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/cardiolens.git
git push -u origin main
```

The `data/` and `artifacts/` folders are needed for the deployed app. Ensure both are committed. The project excludes local virtual environments and credentials with `.gitignore`.

## 2. Deploy using Streamlit Community Cloud

1. Visit https://share.streamlit.io/ and sign in using your GitHub account.
2. Click **Create app** / **New app**, then select your GitHub repo and `main` branch.
3. Set **Main file path** to `app.py` (the project root).
4. Under **Advanced settings**, select **Python 3.12** if available; the bundled models were tested with that version.
5. Deploy. Streamlit installs `requirements.txt` automatically, then runs the app.
6. Open the new app URL and test navigation, synthetic example predictions, SHAP explanations, plots, and dataset filters.

No API keys or Streamlit secrets are required. The published site needs to be online before an end-to-end live check can be performed.

## 3. Verify and troubleshoot

- **`ModuleNotFoundError`**: confirm that `requirements.txt` is at repo root and review the app's build logs.
- **Missing `data/` or `artifacts/` files**: verify that those folders were pushed to GitHub, not only kept on your computer.
- **Model fails to unpickle**: select Python 3.12 and use the pinned dependencies. Only load the included trusted artifact.
- **First SHAP explanation is slow**: it initializes on demand. Try again after initial load; check application logs for a genuine error.
- **Memory issues**: reduce the number of displayed records in interactive filters before adjusting caching or artifact sizes.
- **Top of the app is cut off**: check in another browser window and note the viewport dimensions and screenshot before changing CSS.

## 4. Recommended README update after deployment

Once the Streamlit app actually works, add its verified URL near the top of README.md, for example:

`**Live demo:** https://YOUR-APP-SLUG.streamlit.app`

Do not claim the app is deployed or include a guessed URL before verifying it.
