package FijiInput;

import FijiInput.field.VF;
import fijiPlugin.Dimensions;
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
     * Constructs a UserInput object with the specified parameters.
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

        if (!validImage(img))
            IJ.error("There's something wrong with your image.");

        this.img = new MyImagePlus(img).crop(
                downSampleXY(img.getHeight()),
                downSampleXY(img.getWidth()),
                downSampleZ(img.getNSlices())
        );
        img.setOpenAsHyperStack(true);
        dim = this.img.dim().downSample(null, downSampleFactorXY, downSampleFactorZ.orElse(1));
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
     * @return Input containing the loaded stack and the validated analysis settings.
     * @throws IOException If the configuration file cannot be opened or read.
     * @throws IllegalArgumentException If the configuration is invalid or the
     *         image directory is missing or contains no supported slices.
     * @see #fromJson(StandaloneConfig)
     */
    public static UsrInput fromJson(Path file) throws IOException {
        return fromJson(StandaloneConfig.read(file));
    }

    /**
     * @brief Builds analysis input from settings already read from JSON.
     * @param config Validated configuration. The standalone launcher also uses
     *               its save format to present the results.
     * @return Input for a freshly opened stack, grouped by the configured frame depth.
     * @throws IllegalArgumentException If the image directory is missing or
     *         contains no supported slices.
     */
    public static UsrInput fromJson(StandaloneConfig config) {
        ImagePlus image = ProcessImage.getImagePlus(config.imageDirectory.toString(), config.depth);
        NeighborhoodDim neighborhood = new NeighborhoodDim(config.radiusXY, config.radiusZ, config.zMultiplier);
        StandaloneConfig.VectorRendering vectors = config.rendering;
        return new UsrInput(image, neighborhood, config.heatmap, vectors.mode, config.coherence,
                config.vectorDirectory, vectors.overlay, vectors.magnitude, vectors.spacingXY, vectors.spacingZ,
                config.downsampleXY, config.downsampleZ, config.smoothingPasses, defaultTolerance);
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
                && (!overlay.orElse(false) || (downSampleFactorXY == spacingXY.get() && Objects.equals(downSampleFactorZ.orElse(0), spacingZ.orElse(0))))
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
