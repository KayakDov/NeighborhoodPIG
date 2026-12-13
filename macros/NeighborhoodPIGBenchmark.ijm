// ─────────────────── USER‑ADJUSTABLE SETTINGS ───────────────────
tensor     = 15;              // XY neighborhood radius in pixels
increment  = 5;              // How many extra slices per iteration (5 → 5,10,15…)
start      = 530;
inputDir   = "/home/dov/projects/NieghborhoodPIG/images/input/misize/";
logFile    = "/home/dov/projects/NieghborhoodPIG/orientationJ_times.txt";
// ────────────────────────────────────────────────────────────────

// Get total number of images in the folder
fileList = getFileList(inputDir);
total    = fileList.length;

for (size = start; size <= total; size += increment) {

    // ── OPEN A STACK OF THE FIRST <size> IMAGES ──
    run("Image Sequence...", 
        "open=[" + inputDir + "] sort " + 
        "number=" + size + " starting=1 increment=1 scale=100");
    stackTitle  = getTitle(); // Title of the just‑opened stack
    sliceCount  = nSlices;    // Should equal 'size'
    run("Stack to Hyperstack...", "order=xyczt(default) channels=1 slices=1 frames=" + size + " display=Color");

    // ── RUN NEIGHBORHOOD PIG AND TIME IT ──
    startTime = getTime();
    
    run("Neighborhood PIG", tensor + " true None false false 1 1");
    elapsed = getTime() - startTime;

    // ── CLEAN‑UP ──
    run("Close All");
    run("Collect Garbage");        // Free JVM heap between iterations

    File.append(tensor + ", " + sliceCount + ", " + elapsed, logFile);

    print("Finished stack of " + sliceCount + " slices → " + elapsed + " ms");
}

