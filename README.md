# Neighborhood PIG: A Fiji Plugin for Orientation Analysis

Neighborhood PIG (Pixel Intensity Gradient) is a Fiji plugin designed to analyze image orientation in two and three dimensions, offering a simplified approach similar to OrientationJ with a focus on core functionality. Unlike OrientationJ, Neighborhood PIG uses and requires a GPU. Future versions will hopefully be GPU optional.

This tutorial will guide you through its installation, usage, and interpretation of its outputs. For terminal use, see the [standalone command line](#standalone-command-line).

**Note:** For those unfamiliar with Fiji, it's a distribution of ImageJ, a powerful open-source image processing package. You can download Fiji from the official website: [https://imagej.net/software/fiji/](https://imagej.net/software/fiji/)

---
## Installation

To get started with Neighborhood PIG, follow these two simple steps:

### Step 1: Install the Neighborhood PIG Plugin

1.  Download the `NeighborhoodPIG.jar` file.
2.  Place the `NeighborhoodPIG.jar` file into the `plugins/` folder within your Fiji installation directory.

### Step 2: Install JCuda (Version 12 or Later)

Neighborhood PIG utilizes JCuda for GPU-accelerated computations. The plugin does not currently work without a GPU, though future versions will.

1.  Download the JCuda library (version 12 or later), including its native libraries. These `*.jar` files are available in the `libraries/JCuda12/` folder within this repository.
2.  Place all the downloaded JCuda `*.jar` files into the `jars/` folder within your Fiji installation directory.

**Prerequisite for JCuda:** For JCuda to function, you must have a **compatible NVIDIA GPU** and the **NVIDIA CUDA Toolkit (version 12.x or later)** installed on your system. You can download the CUDA Toolkit from the official NVIDIA Developer website: [https://developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads) Please ensure the CUDA Toolkit version you install is compatible with JCuda 12.

**Important:** If Fiji was open during the installation process, please restart it to ensure all new plugins and libraries are loaded correctly.

---
## Running Neighborhood PIG

### 1. Open an Image or Stack

Before launching the plugin, you must have an image or image stack open in Fiji.

* **To open an image:** Go to `File > Open...` and select your image file.
* **To open an image sequence or folder of images as a stack:** Go to `File > Import > Image Sequence...` or `File > Import > Image Stack...`

### 2. Convert Stack to Hyperstack (if applicable)

If you have opened a stack that represents multiple frames (e.g., time-lapse data) and it's not already a hyperstack, it's highly recommended to convert it. This ensures proper handling of multi-dimensional data.

* Go to `Image > Properties > Hyperstack...` (or `Image > Stacks > Make Hyperstack...` in older Fiji versions).
* In the "Make Hyperstack" dialog, ensure your dimensions (channels, slices, frames) are correctly assigned. Click "OK".

![Donut](images/examples/Donut_Small.jpg)

*Figure 0: A sample image.*

### Optional Gaussian prefilter in Fiji

For noisy or thin fibers, try a light Gaussian blur on a copy of the image before running Neighborhood PIG. Compare the orientations with those from the original image, particularly where nearby fibers approach one another.

1. Choose `Image > Duplicate...`. For a volume, duplicate the full stack. Convert the copy using `Image > Type > 32-bit` to retain fractional intensities during filtering.
2. For a 2D image, choose `Process > Filters > Gaussian Blur...` and try a sigma of **0.8 pixels** as a starting point. If the dialog offers scaled units, leave them unchecked for this pixel value.
3. For a volume, use `Process > Filters > Gaussian Blur 3D...`. For equal physical smoothing in all directions, divide the desired physical sigma by the voxel spacing on each axis. With cubic voxels, try **X = 0.8, Y = 0.8, Z = 0.8**. For the OP_1 stack, adjacent slices are 3.03 times farther apart than adjacent XY pixels, so use **X = 0.8, Y = 0.8, Z = 0.264** (0.8 / 3.03).
4. Run Neighborhood PIG on the filtered copy. For reproducibility, record the voxel spacing, Gaussian sigmas, neighborhood radii, and smoothing pass count. The Gaussian acts on image intensities before differentiation. The plugin’s smoothing passes act on gradient products afterward.

[Fiji/ImageJ Gaussian Blur 3D documentation](https://imagej.net/ij/plugins/gaussian-blur-3d/index.html)

### 3. Select the Neighborhood PIG Plugin

Once your image or stack is ready:

* Navigate to `Plugins > Neighborhood PIG`.

---
## Plugin Options

Upon opening the Neighborhood PIG plugin, a dialog box will appear with several configuration options.

![Neighborhood PIG Plugin Dialog Screenshot](images/examples/Window1.png)

*Figure 1: The first options window.*

### Numerical Input Fields (Integer Values)

1.  **Neighborhood xy radius:**

    * **What this is:** When computing the orientation at a pixel, the structure tensor algorithm considers a square neighborhood surrounding that pixel. This value represents the shortest distance from the center of this neighborhood to the nearest edge in the XY plane.

    * **Example:** If you set this to `5`, the algorithm will analyze an `11 × 11` pixel neighborhood (center pixel + 5 pixels on each side) to compute the orientation of each pixel.

2.  **Neighborhood z radius:**

    * **What this is:** Similar to the XY radius, but for the Z (depth) dimension. This option is only visible if your image stack has a depth dimension (multiple Z-slices).
    * These two values together define the "neighborhood cube." Its volume is calculated as `( neighborhood xy × 2 + 1 )² × ( neighborhood z × 2 + 1 )`.

### Checkboxes

After the numeric fields, you'll find three checkboxes:

1.  **Heatmap:**

    * When checked, this option generates a grayscale heatmap representing the orientation in the picture. White pixels indicate an orientation of π radians, and black, 0 radians.

    * **Sample Output:**
        ![Donut's Orientation Heatmap](images/examples/DonutHeatMap.png)
        *Figure 2: Donut's Orientation Heatmap*

2.  **VectorField:**

    * When checked, this option creates a nematic vector field, visually representing the orientation of the stack. This is particularly useful for visualizing directional information.

    * **Sample Output:**
        ![Donut's Nematic Vector Field](images/examples/DonutVF.png)
        *Figure 3: Donut's nematic vector field, illustrating the directional orientation.*

3.  **Generate Coherence:**

    * When checked, this option produces a heatmap specifically showing the coherence of the orientation. Coherence measures the degree to which the orientation is elliptical versus circular. A coherence of 0 indicates there is no measurable orientation. A coherence of 1 indicates there is a strong orientation, much like an ellipse with a high major axis length to minor axis length ratio.

    * **Sample Output:**
        ![Donut's Coherence Heatmap](images/examples/DonutCoherence.png "Sample Coherence Heatmap")
        *Figure 4: Donut's coherence heatmap.*

### More Numerical Input Fields

1.  **Z axis multiplier:**

    * **What this is:** This field accepts any floating-point value. It allows you to account for differences in pixel spacing between your XY plane and your Z-axis layers. If azimuth angles are coming out too close to 0 or π, then try modulating this.
    * **Example:** If the distance between pixels on different Z-layers is twice the distance between pixels on the same XY plane, enter `2`. If the Z-distance is half, enter `0.5`. This option is only visible if your image has a depth dimension.

2.  **Downsample Factor XY:**

    * **What this is:** This field accepts integer values. If you set this value to `3`, the results will be computed for every third pixel in both the X and Y dimensions. If you set it to `10`, it will be for every tenth pixel, and so on.
    * **Recommendations:**

        * **For a Heatmap:** You'll likely want to set this to `1` for full resolution, unless you are dealing with severe memory limitations.

        * **For a Vector Field (Overlay):** If you intend to superimpose the vector field onto your original image, a value greater than `1` is recommended to provide visual spacing between the vectors, making them easier to interpret.

        * **For a Vector Field (Standalone):** Even if not superimposed, downsampling can reduce the resulting image size, which can be very large otherwise.

![A Slice from a 3D Bacteria Image](images/examples/torusColored.png)
*Figure 5: A slice of a 3D bacteria image (left) and the heatmaps it may generate.*

---
## Vector Field Specific Options (New Window)

If you have selected the "VectorField" checkbox and clicked "OK," a new window will appear with additional options for fine-tuning the vector field visualization.

![Vector Field Options Dialog](images/examples/Window2.png "Vector Field Specific Options Dialog")

*Figure 6: The dialog window for configuring vector field display options.*

1.  **Overlay:**

    * This checkbox will only appear if your image has a depth of `1` (i.e., a single 2D image).
    * If checked, the generated vector field will be directly overlaid on top of your original stack.

    * **Important:** If using this option, ensure that your "spacing" value (described next) is equal to your "Downsample Factor XY" for proper alignment.

2.  **Spacing XY:**

    * **What this is:** This integer value determines the amount of space between the centers of adjacent vectors in the XY plane.

    * **Recommendations:** This value should be greater than `1`. If vectors are too close, they can be difficult to read. If they are too far apart, the image may use up too much memory.

3.  **Spacing Z:**

    * **What this is:** This integer value determines the amount of space between the centers of adjacent vectors in the Z (depth) dimension. This option is only visible if your image stack has a depth dimension.

    * **Recommendations:** This value should be greater than `1`. Similar to XY spacing, proper Z spacing ensures readability of the 3D vector field.

4.  **Vector Magnitude:**

    * **What this is:** This integer value controls the visual length of the vectors in the generated field. Adjust this to make the vectors clearly visible without overwhelming the image.
![Overlay of Donut's Image](images/examples/overlay.png)
*Figure 7: A zoomed-in overlay of Donut.*

---
## Viewing 3D Output

If your original image has depth and you've generated a 3D vector field, you'll likely want to use Fiji's built-in 3D Viewer plugin to explore the results effectively.

* After the Neighborhood PIG process completes, you can typically find the output image/stack in the main Fiji window.
* Go to `Plugins > 3D Viewer`.
* In the 3D Viewer window, you can rotate, zoom, and adjust rendering options to visualize your 3D data, including the vector field.

    * **Sample 3D Vector Field (in 3D Viewer):**
        ![3D Vector Field of Bacteria Culture in Fiji's 3D Viewer](images/examples/posDefect3dVF.jpeg "Example of a 3D Vector Field viewed in Fiji's 3D Viewer")
        *Figure 8: A 3D vector field, best viewed using Fiji's 3D Viewer plugin. The original images were of a 3D bacteria culture; see figure 5.*
![3D Vector Field Generated by a Cylinder](images/examples/cylinder.jpeg)
    *Figure 9: A 3D vector field generated by a cylinder.*

---
## Comparison: Neighborhood PIG vs. OrientationJ

Neighborhood PIG offers significant advantages over the traditional OrientationJ plugin, particularly in terms of performance and dimensionality support.

As illustrated in Figure 10, Neighborhood PIG demonstrates considerably faster processing times when analyzing 2D images. This performance gain is largely due to its utilization of GPU acceleration, a key differentiator from OrientationJ, which relies solely on CPU processing.

Beyond speed, Neighborhood PIG extends its capabilities to the third dimension. While OrientationJ is limited to 2D image analysis, Neighborhood PIG can effectively compute orientation and generate vector fields for 3D image stacks, providing a more comprehensive tool for complex volumetric data.

![Runtime Comparison: OrientationJ vs Neighborhood PIG](images/examples/benchmark.jpeg)
*Figure 10: A plot comparing the runtime of OrientationJ and Neighborhood PIG for 2D images as a function of the number of images, demonstrating Neighborhood PIG's performance advantage.*

---
## Standalone command line

From the repository root, build the JAR and pass it one UTF-8 JSON file. The file contains all analysis settings. Keep the generated `dist/lib/` directory beside the JAR.

```sh
ant clean jar
java -jar dist/NeighborhoodPIG.jar examples/op1.json
```

For the 3D DIADEM OP_1 example, set `image_directory` to the folder containing the 60 numbered TIFF slices. The example uses a 13 × 13 × 5 voxel neighborhood, a Z-to-XY spacing ratio of 3.03, an XY stride of 2 and one smoothing pass. With the example paths, the raw vector and coherence tables are written to `results/OP_1/` in the repository. [OP_1 configuration](examples/op1.json)

For a 2D example using the included test image, save this as `run-2d.json` in the repository root and run `java -jar dist/NeighborhoodPIG.jar run-2d.json`.

```json
{
  "image_directory": "images/input/SingleTest",
  "depth": 1,
  "save_format": "png",
  "radius_xy": 6,
  "heatmap": true,
  "vector_field": "None",
  "coherence": true,
  "downsample_xy": 1,
  "smoothing_passes": 1
}
```

Relative paths in `image_directory` and `vector_directory` start in the JSON file's directory. Rendered PNG and TIFF images go under `N_PIG_images/` in the working directory where Java was started.

| JSON field | Value | When to supply it |
| --- | --- | --- |
| `image_directory` | Directory of individual image slices. Numbered names sort naturally, e.g. `slice2.tif` before `slice10.tif`. | Always |
| `depth` | Positive integer Z slices per frame. Use 1 for 2D. The slice count should be a multiple of the depth. | Always |
| `save_format` | `"png"` or `"tiff"` saves rendered images, `"fiji"` displays them, and `"txt"` selects a run without rendered image files. | Always |
| `radius_xy` | Nonnegative integer radius in pixels along X and Y. | Always |
| `radius_z`, `z_multiplier` | Nonnegative integer radius in slices and positive Z-to-XY voxel spacing ratio, respectively. | 3D |
| `heatmap`, `coherence` | JSON booleans selecting the orientation and coherence images, respectively. | Always |
| `vector_field` | `"None"`, `"Basic"` or `"Color"`. | Always |
| `vector_directory` | Raw vector and coherence text export directory, independent of image output switches and format. | Optional. Omit or use `null` to disable. |
| `vector_spacing_xy`, `vector_magnitude` | Integers of at least 2 giving the spacing and length of drawn vectors. | Basic or Color |
| `vector_spacing_z` | Integer of at least 2 giving Z spacing of drawn vectors. | 3D Basic or Color |
| `overlay` | JSON boolean. When true, `downsample_xy` must equal `vector_spacing_xy`. | 2D Basic or Color |
| `downsample_xy` | Positive integer analysis stride along X and Y. | Always |
| `downsample_z` | Positive integer analysis stride along Z. | 3D |
| `smoothing_passes` | Nonnegative integer neighborhood-sum pass setting. Both 0 and 1 perform one pass. | Always |

Field order is arbitrary. Supply each required field once and omit inapplicable fields. Names and enum values are case-sensitive. Invalid configurations are reported on standard error with exit status 2.

In Java, `UsrInput.fromJson` reads the file once, validates the settings and loads the image stack. The launcher uses the output format stored in the returned input.

```java
UsrInput input = UsrInput.fromJson(Paths.get("examples/op1.json"));
new Launcher(input).run();
```

The JAR uses minimal-json 0.9.5. Its MIT license is included in the bundled dependency. [minimal-json source](https://github.com/ralfstx/minimal-json/tree/0.9.5)

## Running Neighborhood PIG Programmatically (from Macros or Scripts)

Inside Fiji, `run("Neighborhood PIG", options)` operates on the active image. Separate the following tokens with single spaces, in the order shown. Skip rows that do not apply. A macro that passes an empty string opens the dialog.

| Token, in reading order | Value | When to include it |
| --- | --- | --- |
| XY radius | Nonnegative integer | Always |
| Z radius, then Z-to-XY spacing ratio | Nonnegative integer, then positive number | 3D |
| Heatmap, vector field, coherence | Boolean, then `None`, `Basic` or `Color`, then boolean | Always |
| Raw export | A directory path containing no spaces, or `false` to disable | Always |
| XY vector spacing | Integer of at least 2 | Basic or Color |
| Z vector spacing | Integer of at least 2 | 3D Basic or Color |
| Vector length | Integer of at least 2 | Basic or Color |
| Overlay | Boolean | 2D Basic or Color |
| XY stride | Positive integer. For an overlay, enter the same value as the XY vector spacing. | Always |
| Z stride | Positive integer | 3D |
| Smoothing passes | Nonnegative integer | Always |

This macro creates a 2D image, renders a heatmap and overlays a basic vector field. The two `15` values set vector spacing and XY stride. The final `1` selects one smoothing pass.

```ijm
newImage("Example", "8-bit ramp", 64, 64, 1);
run("Neighborhood PIG", "10 true Basic false false 15 10 true 15 1");
```

With an OP_1 volume already open in Fiji, this macro exports raw tables to the `vectors` directory using the pilot's analysis settings.

```ijm
run("Neighborhood PIG", "6 2 3.03 false None false vectors 2 1 1");
```
