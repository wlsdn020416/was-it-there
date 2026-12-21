const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const path = require("node:path");

(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("console", msg => { if(msg.type()==="error") errors.push(msg.text()); });
    page.setDefaultTimeout(5000);
    await page.goto(pathToFileURL(path.resolve("outputs/location/review/index.html")).href);
    assert.match(await page.innerText("#count"), /300$/);
    for (let index=1; index<=5; index++) {
      await page.selectOption("#filter", {index});
      if (await page.locator("img").count()) {
        await page.evaluate(() => Promise.all(Array.from(document.images, img => img.decode())));
        if (await page.isEnabled("#next")) {
          await page.click("#next");
          await page.click("#prev");
        }
      }
    }
    await page.setViewportSize({width:375,height:800});
    await page.selectOption("#filter", {index:1});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log("Location gallery passed");
  } finally {
    await browser.close();
  }
})();
