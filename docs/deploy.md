# Deploying the dashboard to Streamlit Community Cloud

These are the exact steps to put ScreenSmart online. The app runs from a fresh copy of the GitHub repository: it
needs no `data/` or `artifacts/` folder, because it unpacks `deploy/screensmart_bundle.tar.gz` on first start.

## What the hosted app uses

| File | What it does |
|---|---|
| `app/streamlit_app.py` | The dashboard. This is the "main file path". |
| `app/requirements.txt` | Python libraries for the hosted app, with the same versions the models were trained with. Community Cloud uses this file, not the one at the repo root, because it sits next to the main file. |
| `packages.txt` | One Linux package, `libgomp1`, which LightGBM needs. |
| `.streamlit/config.toml` | The dark theme and fonts. It must sit at the repo root, as it does. |
| `deploy/screensmart_bundle.tar.gz` | The trained models, reports and data tables (8 MB). |

Your API keys are not in the repository. You paste them into the app's Secrets (step 4); the app reads them with
`st.secrets`.

## Steps

### 1. Push to GitHub

From the project folder:

```bash
git push origin main
```

The app is built from the `main` branch of `murfroggies/screensmart`.

### 2. Sign in at share.streamlit.io

1. Go to <https://share.streamlit.io>, click **Continue to sign-in**, then **Continue with GitHub**, and sign in
   as `murfroggies`. If this is a new account, fill in the short form and click **Continue**.
   ([Create your account](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/create-your-account))
2. Let Community Cloud read your repositories. Skip this if you have done it before.
   - If "Workspaces" in the upper-left corner shows a warning icon: click it, click **Connect GitHub account**,
     and click **Authorize streamlit**.
   - The repository is private, so it needs one more permission: click your GitHub username in the upper-left
     corner, then **Settings**, then **Linked accounts**. Under "Source control", click **Connect here**, then
     **Authorize streamlit**.

   ([Connect your GitHub account](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account))

### 3. Create the app

1. In your workspace, click **Create app** in the upper-right corner.
2. At "Do you already have an app?", click **Yup, I have an app**.
3. Fill in:
   - **Repository:** `murfroggies/screensmart`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL** (optional): for example `screensmart`, which gives `https://screensmart.streamlit.app`
     if that name is free.
4. Click **Advanced settings** (next step) before you click Deploy.

([Deploy your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy))

### 4. Python version and secrets (in Advanced settings)

1. **Python version:** choose **3.11**. The default is 3.12; the models were trained and tested on 3.11.
2. **Secrets:** paste these lines, with your own keys between the quotes:

   ```toml
   TMDB_API_KEY = "your TMDb key"
   YOUTUBE_API_KEY = "your YouTube Data API key"
   ```

   Optional: add `WIKI_CONTACT = "your email or website"`. Wikipedia asks apps to say who runs them.
3. Click **Save**, then **Deploy**.

You can change the secrets later in the app's settings, under **Secrets**.
([Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management))

Without the keys the app still works: "Find a film", "Fill from TMDb" and "Fetch counts" for trailers are switched
off, and everything else runs.

"Find a film" uses the TMDb key to search and the YouTube key to find the official trailer. It also tries Google
Trends live; Google often blocks requests from Community Cloud's servers, and the page then says so and offers the
"Open Google Trends" link and the CSV upload instead. Lookups are cached for a day. YouTube's free quota allows
about 95 trailer searches a day; when it runs out, the page says so and the trailer link can be pasted later.

### 5. Wait for the first start

The first deploy installs the libraries, which takes a few minutes. The first time the app opens it also unpacks
the bundle and loads the models. In a brand-new environment on a Mac this took about 25 seconds; later starts took
about 5 seconds. Community Cloud's shared machines are slower, so expect longer there.

Check that the forecast page shows Dune: Part Two, and that every page under "Behind the forecast" opens.

### 6. Share the link

The repository is private, so the app is private too: only you can open it at first.

- **Invite people:** open the app, click **Share** in the upper-right corner, type an email address and click
  **Invite**. They get an email with a link. They sign in with Google if their email is a Google account,
  otherwise with a one-time link sent by email. Invited viewers can't invite others.
- **Or make it public:** click **Share**, then **Make this app public**. Anyone with the link can then open it.
  The code stays private on GitHub.
- A workspace can have only one private app at a time.

([Share your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app), see
"Share your private app")

## Updating the app after a code change

Community Cloud picks up a push within a minute or two and reruns `app/streamlit_app.py` with the new code. It
does **not** reload the code under `src/screensmart/`: the copy loaded before the push stays in memory. So after a
push that changes anything in `src/`, the app can stop with an error such as "ImportError: This app has encountered
an error", because the new dashboard asks the old library code for something it doesn't have yet.

After any push that changes `src/`, reboot the app:

1. Go to <https://share.streamlit.io> and sign in.
2. In your workspace, click **⋮** next to the screensmart app, then **Reboot**.
3. Click **Reboot** again to confirm. The app shows "Your app is in the oven" for about a minute, then starts with
   all the new code.

(From inside the app, **Manage app** in the lower-right corner, then **⋮**, then **Reboot app**, does the same.)
A push that only changes `app/` or the docs doesn't need a reboot.

## Updating the app after a retrain

1. Run `.venv/bin/python -m screensmart bundle --dataset real`. This rewrites `deploy/screensmart_bundle.tar.gz`
   with only what the dashboard uses.
2. Commit the new bundle and push, then reboot the app as above. On start, the app unpacks the new bundle because
   it differs from the one it unpacked before.

## Speed and memory

Measured on a Mac (Apple silicon) from a fresh copy of the repository with no `data/` or `artifacts/`, opening the
page with Playwright at 1440x900. Medians of three runs.

| | Before | After |
|---|---|---|
| Cold start (server start to forecast shown) | 6.0 s | 5.0 s |
| New browser session | 1.9 s | 1.6 s |
| Switching to a new film | 1.6 s | 1.2 s |
| Switching back to a film already shown | 0.8 to 1.0 s | 0.8 to 1.0 s, forecasts reused from the cache |
| Peak memory | 488 MB | 341 MB |
| Bundle size | 25 MB | 8 MB |

What changed:

- The bundle keeps only the chosen Stage One model, the quantile pair for the 80% range, the chosen tier model with
  its calibration, the two early-stage models, the reports and the data tables. The main model file went from
  65 MB to 5 MB. Forecasts from the slim bundle were checked against the full models: identical for 75 forecasts
  and 25 best-weekend charts.
- Models load once per server with `st.cache_resource` and are shared by every visitor.
- Forecasts and the best-weekend chart are cached per film and settings, so a rerun that changes nothing else does
  not recompute them.
- The dashboard no longer imports the training pipeline (charts, experiments, causal analysis).

Most of what remains in a new session is the browser loading Streamlit itself: the app's own work for a returning
film takes about 0.1 to 0.3 s.

Memory: about 350 MB at peak, against Community Cloud's limit of 690 MB minimum and 2.7 GB maximum per app
([App resources and limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#resource-limits)).

## If something goes wrong

- Open the app and click **Manage app** in the lower-right corner to see the logs. Only you see them.
- "This app has gone over its resource limits": click **Manage app**, then reboot.
- "ImportError" right after a push: the app is still running the old code in `src/`. Reboot it (see "Updating the
  app after a code change").
- A library error at install time: check that the Python version in Advanced settings is 3.11.
