const {chromium}=require("playwright-core");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1280,height:940}});
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 page.on("console",m=>{if(m.type()==="error")errors.push(m.text())});
 page.setDefaultTimeout(4000);
 await page.goto(pathToFileURL(path.resolve("web/legacy/index.html")).href);
 assert.deepEqual(errors,[]);
 assert(await page.isVisible("#details"));
 await page.selectOption("#visibility","clear");
 await page.click("#auto");
 assert.equal(await page.inputValue("#visibility"),"unchecked");
 await page.selectOption("#visibility","clear");
 assert.equal(await page.getAttribute("#auto","aria-pressed"),"true");
 assert(await page.isVisible("#details"));
 const [autoFile]=await Promise.all([page.waitForEvent("download"),page.click("#save")]);
 const autoRecord=JSON.parse(require("node:fs").readFileSync(await autoFile.path(),"utf8"));
 assert.equal(autoRecord.alignment.mode,"auto");
 assert.equal(autoRecord.visibility,"clear");
 assert(Math.abs(autoRecord.before[0][0]-autoRecord.after[0][0]+38/1162)<.005);
 if(process.env.WIT_SCREEN)await page.screenshot({path:process.env.WIT_SCREEN});
 const pixels=()=>page.evaluate(()=>document.querySelector("#right").toDataURL());
 const original=await pixels();
 await page.click("#heat");assert.notEqual(await pixels(),original);
 await page.selectOption("#sample","outside");
 assert(await page.isHidden("#details"));
 assert(await page.isDisabled("#verdict"));
 const [download]=await Promise.all([page.waitForEvent("download"),page.click("#save")]);
 const record=JSON.parse(require("node:fs").readFileSync(await download.path(),"utf8"));
 assert.equal(record.state,"outside");
 assert(await page.isDisabled("#visibility"));
 await page.selectOption("#sample","same");
 await page.selectOption("#verdict",{index:1});
 await page.click("#swap");
 assert.equal(await page.inputValue("#verdict"),"");
 assert(await page.isHidden("#details"));
 const img=await page.evaluate(()=>panels[0].photo.canvas.toDataURL("image/jpeg").split(",")[1]);
 for(const i of [0,1]){
   await page.locator("input[type=file]").nth(i).setInputFiles({name:"local.jpg",mimeType:"image/jpeg",buffer:Buffer.from(img,"base64")});
   await page.waitForFunction(n=>document.querySelector("#sample").value==="real"&&!!panels[n].photo,i);
 }
 await page.check("#confirm");
 assert.equal(await page.getAttribute("#auto","aria-pressed"),"true");
 await page.locator("article canvas").nth(1).click({position:{x:300,y:160}});
 assert(await page.isVisible("#details"));
 await page.click("#redo");
 assert(await page.isHidden("#details"));
 for(const i of [0,1]){
   const c=page.locator("article canvas").nth(i);
   for(const [x,y] of [[50,50],[480,50],[480,270],[50,270]])await c.click({position:{x,y}});
 }
 await page.locator("article canvas").nth(1).click({position:{x:300,y:160}});
 assert(await page.isVisible("#details"));
 await page.click("#undo");assert(await page.isHidden("#details"));
 const flat=await page.evaluate(()=>{
   const c=document.createElement("canvas");c.width=800;c.height=480;
   return c.toDataURL("image/jpeg").split(",")[1];
 });
 await page.locator("input[type=file]").first().setInputFiles({name:"flat.jpg",mimeType:"image/jpeg",buffer:Buffer.from(flat,"base64")});
 await page.waitForFunction(()=>!document.querySelector("#confirm").checked);
 await page.check("#confirm");
 assert.match(await page.innerText("#quality"),/자동 정렬 보류/);
 assert(await page.isDisabled("#save"));
 await page.setViewportSize({width:390,height:820});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=390));
 assert.deepEqual(errors,[]);
 console.log("Chrome OK: local JPEG, projection, heat, outside, export, reset, undo, mobile width");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
