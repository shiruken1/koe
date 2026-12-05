const demoImage = document.querySelector("#demo-image");
const demoDialog = document.querySelector("#demo-dialog");
const openDemo = document.querySelector("#open-demo");
const demoLoading = document.querySelector("#demo-loading");
const demoError = document.querySelector("#demo-error");

function showDemoState() {
  const loaded = demoImage.naturalWidth > 0;
  demoLoading.hidden = true;
  demoImage.hidden = !loaded;
  demoError.hidden = loaded;
  openDemo.hidden = !loaded || typeof demoDialog.showModal !== "function";
}

demoImage.addEventListener("load", showDemoState);
demoImage.addEventListener("error", showDemoState);
if (demoImage.complete) {
  showDemoState();
} else {
  demoLoading.hidden = false;
}

openDemo.addEventListener("click", () => demoDialog.showModal());
demoDialog.addEventListener("click", (event) => {
  if (event.target === demoDialog) {
    demoDialog.close();
  }
});
