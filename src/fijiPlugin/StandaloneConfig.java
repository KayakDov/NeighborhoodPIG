package fijiPlugin;

import FijiInput.UsrInput;
import FijiInput.field.VF;
import ij.ImagePlus;
import imageWork.ProcessImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Optional;

/**
 * @brief Maps a standalone JSON configuration to the settings used by Launcher.
 *
 * Depth determines which Z settings apply. The vector field mode determines
 * which drawing settings apply. The raw vector export has its own destination
 * and can be enabled in any drawing mode.
 */
final class StandaloneConfig {
    /** Directory containing the naturally ordered input slices. */
    private final Path imageDirectory;
    /** Number of Z slices per frame. A depth of one selects 2D analysis. */
    private final int depth;
    /** How to present or save rendered images. */
    private final Launcher.Save saveFormat;
    /** Radii in voxels and, for volumes, the Z-to-XY voxel spacing ratio. */
    private final NeighborhoodDim neighborhood;
    /** Whether to render orientation angles. */
    private final boolean heatmap;
    /** Whether to render a coherence image. */
    private final boolean coherence;
    /** Vector field drawing options for the selected dimension and mode. */
    private final VectorRendering rendering;
    /** Directory for raw vector and coherence tables, when requested. */
    private final Optional<Path> vectorDirectory;
    /** Distance in slices between sampled Z positions in a volume. */
    private final Optional<Integer> downsampleZ;
    /** Distance in pixels between sampled positions along X and Y. */
    private final int downsampleXY;
    /** Neighborhood-sum pass setting supplied to the structure tensor computation. */
    private final int smoothingPasses;

    /**
     * @brief Validates the settings before opening any image slices.
     * @param file Path to a UTF-8 JSON object. Relative image and raw export
     *             paths inside the object resolve from this file's directory.
     * @return Settings ready to pass to run().
     * @throws IOException If the configuration file cannot be opened or read.
     * @throws IllegalArgumentException If the JSON or its settings are invalid.
     */
    static StandaloneConfig read(Path file) throws IOException {
        return new StandaloneConfig(JsonFields.read(file), file.toAbsolutePath().getParent());
    }

    /**
     * @brief Reads the fields for the requested image dimension and output modes.
     * @param fields Unconsumed top-level configuration fields.
     * @param directory Absolute path of the directory containing the JSON file.
     * @throws IllegalArgumentException If a required field is missing, a value
     *         is invalid, a supplied field is unused, or the overlay strides differ.
     */
    private StandaloneConfig(JsonFields fields, Path directory) {
        imageDirectory = directory.resolve(fields.string("image_directory")).normalize();
        depth = fields.integer("depth", 1);
        boolean hasZ = depth > 1;
        saveFormat = readChoice(fields, "save_format", Launcher.Save.class);
        neighborhood = readNeighborhood(fields, hasZ);
        heatmap = fields.bool("heatmap");
        coherence = fields.bool("coherence");
        rendering = new VectorRendering(fields, hasZ);
        vectorDirectory = readVectorDirectory(fields, directory);

        downsampleXY = fields.integer("downsample_xy", 1);
        downsampleZ = readIntegerIf(fields, hasZ, "downsample_z", 1);
        smoothingPasses = fields.integer("smoothing_passes", 0);
        fields.requireAllConsumed();
        rendering.checkOverlayStride(downsampleXY);
    }

    /** @brief Selects the drawing mode and its mode-specific geometry. */
    private static final class VectorRendering {
        /** None, Basic or Color. */
        final VF mode;
        /** XY vector spacing when drawing a field. */
        final Optional<Integer> spacingXY;
        /** Z vector spacing when drawing a 3D field. */
        final Optional<Integer> spacingZ;
        /** Drawn vector length when drawing a field. */
        final Optional<Integer> magnitude;
        /** Whether to draw over the input image when rendering a 2D field. */
        final Optional<Boolean> overlay;

        /**
         * @brief Reads the mode and consumes its drawing options.
         * @param fields Configuration containing the vector field mode.
         * @param hasZ True for a volume. Z spacing applies to volumes and
         *             the overlay switch applies to single-slice images.
         * @throws IllegalArgumentException If a required drawing option is missing or invalid.
         */
        VectorRendering(JsonFields fields, boolean hasZ) {
            mode = readChoice(fields, "vector_field", VF.class);
            spacingXY = readIntegerIf(fields, mode.is(), "vector_spacing_xy", 2);
            spacingZ = readIntegerIf(fields, mode.is() && hasZ, "vector_spacing_z", 2);
            magnitude = readIntegerIf(fields, mode.is(), "vector_magnitude", 2);
            overlay = mode.is() && !hasZ ? Optional.of(fields.bool("overlay")) : Optional.empty();
        }

        /**
         * @brief Checks that the 2D overlay uses the same XY stride as the analysis.
         * @param downsampleXY Analysis stride in input pixels.
         * @throws IllegalArgumentException If an enabled overlay uses a different spacing.
         */
        void checkOverlayStride(int downsampleXY) {
            if (overlay.orElse(false) && downsampleXY != spacingXY.get()) {
                throw new IllegalArgumentException("overlay requires downsample_xy to equal vector_spacing_xy.");
            }
        }
    }

    /**
     * @brief Reads the voxel radii and relative spacing used by the neighborhood.
     * @param fields Configuration containing the neighborhood settings.
     * @param hasZ True to read the Z radius and positive Z-to-XY spacing ratio.
     * @return Geometry for a square in 2D or a box in 3D.
     * @throws IllegalArgumentException If a required radius or spacing is missing or invalid.
     */
    private static NeighborhoodDim readNeighborhood(JsonFields fields, boolean hasZ) {
        int xy = fields.integer("radius_xy", 0);
        Optional<Integer> z = readIntegerIf(fields, hasZ, "radius_z", 0);
        Optional<Double> scale = hasZ ? Optional.of(fields.positiveNumber("z_multiplier")) : Optional.empty();
        return new NeighborhoodDim(xy, z, scale);
    }

    /**
     * @brief Reads an integer only when its setting applies.
     * @param fields Configuration to read from.
     * @param enabled Whether this run requires the field.
     * @param name Exact JSON field name.
     * @param minimum Inclusive lower bound.
     * @return The integer when enabled, otherwise an empty optional. A disabled
     *         field present in the file stays unread for the final validation.
     * @throws IllegalArgumentException If an enabled field is missing or invalid.
     */
    private static Optional<Integer> readIntegerIf(JsonFields fields, boolean enabled, String name, int minimum) {
        return enabled ? Optional.of(fields.integer(name, minimum)) : Optional.empty();
    }

    /**
     * @brief Resolves the destination for raw vector and coherence tables.
     * @param fields Configuration with an optional vector_directory member.
     * @param directory Absolute directory containing the JSON file.
     * @return The normalized destination, or empty if omitted or set to null.
     * @throws IllegalArgumentException If the value is blank, has the wrong type,
     *         or cannot be used as a path.
     */
    private static Optional<Path> readVectorDirectory(JsonFields fields, Path directory) {
        return fields.absentOrNull("vector_directory") ? Optional.empty()
                : Optional.of(directory.resolve(fields.string("vector_directory")).normalize());
    }

    /**
     * @brief Matches a JSON string to a case-sensitive enumeration name.
     * @tparam E Enumeration defining the available choices.
     * @param fields Configuration to read from.
     * @param name Required string field.
     * @param type Class containing the allowed enumeration constants.
     * @return The matching constant.
     * @throws IllegalArgumentException If the field is missing or has an unrecognized value or type.
     */
    private static <E extends Enum<E>> E readChoice(JsonFields fields, String name, Class<E> type) {
        String value = fields.string(name);
        try {
            return Enum.valueOf(type, value);
        } catch (IllegalArgumentException ex) {
            throw new IllegalArgumentException(name + " must be one of " + Arrays.toString(type.getEnumConstants()));
        }
    }

    /**
     * @brief Opens the naturally ordered slices, groups them into frames of
     *        the configured depth, and runs the same Launcher used by Fiji.
     */
    void run() {
        ImagePlus image = ProcessImage.getImagePlus(imageDirectory.toString(), depth);
        UsrInput settings = new UsrInput(image, neighborhood, heatmap, rendering.mode, coherence,
                vectorDirectory, rendering.overlay, rendering.magnitude, rendering.spacingXY, rendering.spacingZ,
                downsampleXY,
                downsampleZ, smoothingPasses, UsrInput.defaultTolerance);
        new Launcher(settings, saveFormat).run();
    }
}
