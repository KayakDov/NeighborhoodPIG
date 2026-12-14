package FijiInput;

import FijiInput.field.VF;
import fijiPlugin.Dimensions;
import fijiPlugin.Launcher.Save;
import fijiPlugin.NeighborhoodDim;
import ij.IJ;
import ij.ImagePlus;
import ij.process.ImageConverter;
import imageWork.MyImagePlus;
import imageWork.ProcessImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;

/**
 * @brief Analysis settings shared by the Fiji dialog, Fiji macros and standalone JSON runs.
 * @author E. Dov Neimand
 */
public class UsrInput {

    public final static double defaultTolerance = 1e-5f;

    public final MyImagePlus img;
    public final Dimensions dim;

    /** How the launcher presents or saves rendered images. */
    public final Save saveFormat;

    /**
     * The dimensions of the neighborhood used for processing.
     */
    public final NeighborhoodDim neighborhoodSize;

    /**
     * A boolean indicating whether to generate a heatmap.
     */
    public final boolean heatMap;

    /**
     * Rendering mode for the vector field.
     */
    public final VF vectorField;

    /**
     * Should the vector field overlay the image?
     */
    public final Optional<Boolean> overlay;

    /**
     * A boolean indicating whether to generate coherence information.
     */
    public final boolean coherence;

    /**
     * Directory for the raw vector and coherence tables, when requested.
     */
    public final Optional<Path> saveDatToDir;

    /**
     * The spacing between vectors in the generated vector field in the xy
     * plane.
     */
    public final Optional<Integer> spacingXY;

    /**
     * The spacing between vectors in the generated vector field in the z plane.
     */
    public final Optional<Integer> spacingZ;

    /**
     * The magnitude of the vectors in the generated vector field.
     */
    public final Optional<Integer> vfMag;

    /**
     * The tolerance value used in processing.
     */
    public final double tolerance;
    
    /**
     * The number of passes made by neighborhood sum.
     */
    public final int filter;

    /**
     * 1 in every how many pixels has its structure tensor eiganvector computed
     * computed in the X any Y dimensions.
     */
    public final int downSampleFactorXY;

    /**
     * 1 in every how many pixels has its structure tensor eiganvector computed
     * computed in the Z dimension.
     */
    public final Optional<Integer> downSampleFactorZ;

    /**
     * @brief Constructs analysis input for display in Fiji.
     *
     * @param img The image to be analyzed.
     * @param neighborhoodSize The dimensions of the neighborhood.
     * @param heatMap Whether to generate a heatmap.
     * @param vectorField Rendering mode for the vector field.
     * @param useCoherence Whether to generate coherence information.
     * @param saveDatToDir Directory for raw export, or an empty optional to disable it.
     * @param vfOverlay true if the vector field should overlay the image, false
     * if it should not, absent if this is not a 2d image with a request for a
     * vector field.
     * @param vfSpacingXY The spacing between vectors in the vector field.
     * @param vfMag The magnitude of the vectors in the vector field.
     * @param tolerance The tolerance value.
     * @param downSampleFactorXY The downsample factor for XY dimensions.
     * @param vfSpacingZ The spacing between vectors in the Z dimension.
     * @param downSampleFactorZ The downsample factor for Z dimension.
     * @param filter Neighborhood-sum pass setting.
     */
    public UsrInput(ImagePlus img, NeighborhoodDim neighborhoodSize, boolean heatMap, VF vectorField,
            boolean useCoherence, Optional<Path> saveDatToDir, Optional<Boolean> vfOverlay,
            Optional<Integer> vfMag, Optional<Integer> vfSpacingXY, Optional<Integer> vfSpacingZ,
            int downSampleFactorXY, Optional<Integer> downSampleFactorZ, int filter, double tolerance) {
        this(Save.fiji, img, neighborhoodSize, heatMap, vectorField, useCoherence, saveDatToDir,
                vfOverlay, vfMag, vfSpacingXY, vfSpacingZ, downSampleFactorXY, downSampleFactorZ, filter, tolerance);
    }

    /**
     * @brief Combines an open image with the settings supplied by the Fiji dialog or plug-in call.
     * @param saveFormat Destination format for rendered images.
     * @param img Active image.
     * @param neighborhoodSize Voxel radii and relative slice spacing.
     * @param heatMap Whether to render orientations.
     * @param vectorField Vector drawing mode.
     * @param useCoherence Whether to render coherence.
     * @param saveDatToDir Optional directory for raw vector and coherence tables.
     * @param vfOverlay Optional 2D overlay switch.
     * @param vfMag Drawn vector length.
     * @param vfSpacingXY Drawing spacing along X and Y.
     * @param vfSpacingZ Drawing spacing in Z for a volume.
     * @param downSampleFactorXY Analysis stride along X and Y.
     * @param downSampleFactorZ Analysis stride in Z for a volume.
     * @param filter Neighborhood-sum pass setting.
     * @param tolerance Numerical tolerance used by the analysis.
     */
    private UsrInput(Save saveFormat, ImagePlus img, NeighborhoodDim neighborhoodSize, boolean heatMap,
            VF vectorField, boolean useCoherence, Optional<Path> saveDatToDir, Optional<Boolean> vfOverlay,
            Optional<Integer> vfMag, Optional<Integer> vfSpacingXY, Optional<Integer> vfSpacingZ,
            int downSampleFactorXY, Optional<Integer> downSampleFactorZ, int filter, double tolerance) {
        this.saveFormat = saveFormat;
        this.neighborhoodSize = neighborhoodSize;
        this.heatMap = heatMap;
        this.vectorField = vectorField;
        this.coherence = useCoherence;
        this.saveDatToDir = saveDatToDir;
        this.vfMag = vfMag;
        this.tolerance = tolerance;
        this.downSampleFactorXY = downSampleFactorXY;
        this.overlay = vfOverlay;
        this.spacingXY = vfSpacingXY;
        this.spacingZ = vfSpacingZ;
        this.downSampleFactorZ = downSampleFactorZ;
        this.filter = filter;

        this.img = prepareImage(img);
        dim = sampledDimensions();
    }

    /**
     * @brief Converts the image to grayscale if necessary and crops it to full sampling strides.
     * @param source Image supplied by Fiji or loaded from disk.
     * @return The image stack used by the analysis.
     */
    private MyImagePlus prepareImage(ImagePlus source) {
        if (!validImage(source))
            IJ.error("There's something wrong with your image.");

        MyImagePlus cropped = new MyImagePlus(source).crop(downSampleXY(source.getHeight()),
                downSampleXY(source.getWidth()), downSampleZ(source.getNSlices()));
        source.setOpenAsHyperStack(true);
        return cropped;
    }

    /**
     * @brief Computes the dimensions of the cropped stack at the configured strides.
     * @return Dimensions used to sample the structure tensor.
     */
    private Dimensions sampledDimensions() {
        return img.dim().downSample(null, downSampleFactorXY, downSampleFactorZ.orElse(1));
    }

    /**
     * Checks that the image is selected and gray scale.
     *
     * @param imp The image.
     * @return true if the image is selected and gray scale, false otherwise.
     */
    private static boolean validImage(ImagePlus imp) {

        if (imp == null) {
            ij.IJ.showMessage("No image open.");
            return false;
        }
        if (imp.getType() != ImagePlus.GRAY32
                && imp.getType() != ImagePlus.GRAY16
                && imp.getType() != ImagePlus.GRAY8) {
            ij.IJ.showMessage("Image is being converted to grayscale.");
            ImageConverter converter = new ImageConverter(imp);
            converter.convertToGray32(); // Convert to 32-bit grayscale for consistency
        }
        return true;
    }

    /**
     * @brief Reads positional Fiji macro tokens for the active image.
     *
     * Read neighborhood geometry first, then heatmap, vector mode, coherence,
     * and the raw export directory (or false). A drawn field adds spacing and
     * length, plus an overlay switch in 2D. Sampling strides and the smoothing pass count
     * come last. Z geometry, Z spacing and Z stride apply only to volumes.
     *
     * @param strings Macro tokens in that order, with inapplicable tokens omitted.
     * @param img Active Fiji image whose slice count determines the dimension.
     * @return Settings for analyzing the active image.
     * @throws IllegalArgumentException If a token cannot be parsed as the expected type.
     * @throws ArrayIndexOutOfBoundsException If a required token is missing.
     */
    public static UsrInput fromStrings(String[] strings, ImagePlus img) {

        System.out.println("FijiInput.UserInput.fromStrings()" + Arrays.toString(strings));

        System.out.println("--- Parsing User Input from Strings ---");

        boolean hasZ = img.getNSlices() > 1;
        System.out.println("Determined hasZ: " + hasZ);

        StringIter si = new StringIter(strings);

        int xyR = ParseInt.from(si, "xy neighborhood radius").get();

        Optional<Integer> zR = ParseInt.from(si, "z neighborhood radius", hasZ);

        Optional<Double> distBetweenAdjacentLayer = ParseReal.from(si, "distance factor for adjacent layers", hasZ);

        boolean heatMap = ParseBool.from(si, "make heatmap").get();

        VF vectorField = ParseEnum.from(si, VF.class, "make vector field").get();

        Boolean coherence = ParseBool.from(si, "make coherence").get();

        Optional<Path> saveVectors = ParsePath.from(si, "save vectors to dat file");

        Optional<Integer> vectorFieldSpacingXY = ParseInt.from(si, "xy spacing", vectorField.is());

        Optional<Integer> vectorFieldSpacingZ = ParseInt.from(si, "z spacing", hasZ && vectorField.is());

        Optional<Integer> vectorFieldMagnitude = ParseInt.from(si, "vector magnitude", vectorField.is());

        Optional<Boolean> overlay = ParseBool.from(si, "overlay vector field", vectorField.is() && !hasZ);

        int downSampleXY = ParseInt.from(si, "down sample xy").get();

        Optional<Integer> downSampleZ = ParseInt.from(si, "down sample z", hasZ);
        
        int filter = ParseInt.from(si, "filter").get();

        System.out.println("--- Finished Parsing User Input ---");

        return new UsrInput(
                Save.png,
                img,
                new NeighborhoodDim(xyR, zR, distBetweenAdjacentLayer),
                heatMap,
                vectorField,
                coherence,
                saveVectors,
                overlay,
                vectorFieldMagnitude,
                vectorFieldSpacingXY,
                vectorFieldSpacingZ,
                downSampleXY,
                downSampleZ,
                filter,
                defaultTolerance
        );
    }

    /**
     * @brief Builds analysis input from a standalone JSON file and its image slices.
     * @param file Path to the UTF-8 configuration. Relative image and raw export
     *             directories resolve from the directory containing this file.
     * @return Input containing the loaded stack, the analysis settings and the output format.
     * @throws IOException If the configuration file cannot be opened or read.
     * @throws IllegalArgumentException If the configuration is invalid or the
     *         image directory is missing or contains no supported slices.
     */
    public static UsrInput fromJson(Path file) throws IOException {
        JsonFields fields = JsonFields.read(file);
        Path imageDirectory = fields.path("image_directory");
        int depth = fields.integer("depth", 1);
        return new UsrInput(fields, imageDirectory, depth);
    }

    /**
     * @brief Reads settings directly into this input, then opens the configured stack.
     * @param fields JSON reader with the image directory and depth already consumed.
     * @param imageDirectory Resolved directory of naturally ordered slices.
     * @param depth Number of Z slices per frame.
     * @throws IllegalArgumentException If settings are invalid or the image directory
     *         is missing or contains no supported slices.
     */
    private UsrInput(JsonFields fields, Path imageDirectory, int depth) {
        boolean hasZ = depth > 1;
        saveFormat = fields.choice("save_format", Save.class);
        neighborhoodSize = readJsonNeighborhood(fields, hasZ);
        heatMap = fields.bool("heatmap");
        coherence = fields.bool("coherence");
        vectorField = fields.choice("vector_field", VF.class);
        spacingXY = fields.integerIf("vector_spacing_xy", 2, vectorField.is());
        spacingZ = fields.integerIf("vector_spacing_z", 2, vectorField.is() && hasZ);
        vfMag = fields.integerIf("vector_magnitude", 2, vectorField.is());
        overlay = vectorField.is() && !hasZ ? Optional.of(fields.bool("overlay")) : Optional.empty();
        saveDatToDir = fields.optionalPath("vector_directory");
        downSampleFactorXY = fields.integer("downsample_xy", 1);
        downSampleFactorZ = fields.integerIf("downsample_z", 1, hasZ);
        filter = fields.integer("smoothing_passes", 0);
        tolerance = defaultTolerance;

        fields.requireAllConsumed();
        if (!hasMatchingOverlaySpacing())
            throw new IllegalArgumentException("overlay requires downsample_xy to equal vector_spacing_xy.");
        img = prepareImage(ProcessImage.getImagePlus(imageDirectory.toString(), depth));
        dim = sampledDimensions();
    }

    /**
     * @brief Reads neighborhood radii in voxels and the relative spacing for a volume.
     * @param fields JSON reader containing the geometry settings.
     * @param hasZ Whether this image has multiple slices per frame.
     * @return Geometry for the structure tensor neighborhood.
     * @throws IllegalArgumentException If a required radius or spacing is missing or invalid.
     */
    private static NeighborhoodDim readJsonNeighborhood(JsonFields fields, boolean hasZ) {
        int xy = fields.integer("radius_xy", 0);
        Optional<Integer> z = fields.integerIf("radius_z", 0, hasZ);
        Optional<Double> scale = hasZ ? Optional.of(fields.positiveNumber("z_multiplier")) : Optional.empty();
        return new NeighborhoodDim(xy, z, scale);
    }

    /**
     * @brief Checks that drawn vectors align with sampled pixels when an overlay is requested.
     * @return True when the overlay is disabled or its spacing matches the analysis strides.
     */
    private boolean hasMatchingOverlaySpacing() {
        return !overlay.orElse(false) || (downSampleFactorXY == spacingXY.get()
                && Objects.equals(downSampleFactorZ.orElse(0), spacingZ.orElse(0)));
    }

    /**
     * Checks if the parameters are valid.
     *
     * @return true if the parameters are valid, false otherwise.
     */
    public boolean validParamaters() {

        return neighborhoodSize.valid()
                && spacingXY.orElse(2) > 1
                && spacingZ.orElse(2) > 1
                && vfMag.orElse(2) > 1
                && tolerance > 0
                && hasMatchingOverlaySpacing()
                && downSampleFactorXY >= 1
                && downSampleFactorZ.orElse(2) >= 1;
    }

    /**
     * The greatest multiple of downSample that is less than origSample.
     *
     * @param origSample An integer.
     * @return The greatest multiple of downSample that is less than origSample.
     */
    public final int downSampleXY(int origSample) {
        return (origSample / downSampleFactorXY) * downSampleFactorXY;
    }

    /**
     * The greatest multiple of downSampleFactorZ that is less than origSample.
     *
     * @param origSample An integer.
     * @return The greatest multiple of downSampleFactorZ that is less than
     * origSample.
     */
    public final int downSampleZ(int origSample) {
        return (origSample / downSampleFactorZ.orElse(1)) * downSampleFactorZ.orElse(1);
    }

    @Override
    public String toString() {
        return "UserInput {\n"
                + "  neighborhoodSize           = " + neighborhoodSize + ",\n"
                + "  heatMap                    = " + heatMap + ",\n"
                + "  vectorField                = " + vectorField + ",\n"
                + "  overlay                   = " + overlay + ",\n"
                + "  useCoherence               = " + coherence + ",\n"
                + "  saveVectorsToFile          = " + saveDatToDir + ",\n" // NEW TOSTRING ENTRY
                + "  vfSpacingXY                = " + spacingXY + ",\n"
                + "  vfSpacingZ                 = " + spacingZ + ",\n"
                + "  vfMag                      = " + vfMag + ",\n"
                + "  tolerance                  = " + tolerance + ",\n"
                + "  downSampleFactorXY         = " + downSampleFactorXY + ",\n"
                + "  downSampleFactorZ          = " + downSampleFactorZ + "\n"
                + '}';
    }

}
