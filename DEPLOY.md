# Putting GestureDoc online (GitHub + Render)

The hosted copy is a **read-only demo**: visitors can use built-in gestures, air writing, templates,
editing, PDF and the public-data model, but cannot record, train or change gestures. The video stays in
the visitor's browser; hand landmarks and document text are sent to your hosted server.

## 1. Put the code on GitHub
1. Sign in at https://github.com and click **New repository**. Name it `gesturedoc`. Create it.
2. On the new repository page choose **uploading an existing file**.
3. Open the `GestureDoc_for_GitHub` folder, select **everything inside it** and drag it into the page.
4. Click **Commit changes**.

Use that folder, not the working project folder: the web upload does not read `.gitignore`, and the working
folder contains your recordings in `data/`.

## 2. Deploy on Render
1. Sign in at https://render.com with your GitHub account.
2. **New** > **Web Service**, then pick the `gesturedoc` repository.
3. Runtime / language: **Docker** (Render finds the `Dockerfile`). Instance type: **Free**.
4. Click **Deploy**. The first build takes several minutes.
5. Open the `https://....onrender.com` link in Chrome or Edge and allow the camera.

Screen names on GitHub and Render may differ a little from these.

## 3. Optional: also show it on Netlify
Netlify cannot run the Python server. It serves the website files and forwards server requests to Render,
so **deploy on Render first**.
1. Copy your Render address, for example `https://gesturedoc-abcd.onrender.com` (no slash at the end).
2. On GitHub open `netlify.toml`, click the pencil icon, replace `YOUR-RENDER-NAME` with the name from
   your Render address (`gesturedoc-abcd` in the example) and click **Commit changes**.
3. Sign in at https://app.netlify.com with GitHub, choose **Add new site** > **Import an existing project**
   > GitHub, and pick the `gesturedoc` repository. Netlify reads `netlify.toml`; no build command is needed.
4. Click **Deploy**, then open the `https://....netlify.app` link.

If the Netlify page loads but shows "Cannot reach backend", the Render address in `netlify.toml` is wrong
or the Render service is asleep: open the Render link once, wait, and reload.
## Good to know
- Free instances sleep when unused, so the first visit afterwards is slow.
- Anyone with the link can use the demo. Delete the Render service when you no longer need it.
- Updating: upload the changed files to GitHub again; Render redeploys.
- Keep `datasets/raw/LICENSE-kinivi.txt` in the repository (Apache-2.0 dataset licence).
