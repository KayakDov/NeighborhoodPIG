print("Running correct macro version");


// --- 1. Define the image directory (must be an absolute path) ---
imageDirectory = "/home/dov/projects/NieghborhoodPIG/images/input/cyl";

// --- 2. Load image sequence ---
run("Image Sequence...", "open=[" + imageDirectory + "/] sort");

if (nImages() == 0) {
    showMessage("Image Not Found", "No image was opened.");
    exit();
}

// --- 3. Set hyperstack dimensions ---
nChannels = 1;
nSlices = 50;
nFrames = 3;

stackSize = nSlices(); // total slices in stack
expectedSize = nChannels * nSlices * nFrames;

if (stackSize != expectedSize) {
    showMessage("Dimension Mismatch", 
        "Imported stack has " + stackSize + " slices, expected " + expectedSize);
    exit();
}

run("Properties...", "channels=" + nChannels +
                      " slices=" + nSlices +
                      " frames=" + nFrames +
                      " unit=pixel pixel_width=1.0 pixel_height=1.0 voxel_depth=1.0 frame_interval=1.0");


// Uncomment the following line to render the 3D orientation and coherence images.
// run("Neighborhood PIG", "5 5 1.0 true None true false 1 1 1");
