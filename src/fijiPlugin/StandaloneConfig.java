package fijiPlugin;

import FijiInput.UsrInput;
import FijiInput.field.VF;
import ij.ImagePlus;
import imageWork.ProcessImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Optional;

/** @brief Settings for a standalone run. Relative paths start in the JSON file's directory. */
final class StandaloneConfig {
    private final Path imageDirectory;
    private final int depth;
    private final Launcher.Save saveFormat;
    private final NeighborhoodDim neighborhood;
    private final boolean heatmap, coherence;
    private final VectorRendering rendering;
    private final Optional<Path> vectorDirectory;
    private final Optional<Integer> downsampleZ;
    private final int downsampleXY, smoothingPasses;

    /** @brief Loads and validates the settings before opening the image stack. */
    static StandaloneConfig read(Path file) throws IOException {
        return new StandaloneConfig(JsonFields.read(file), file.toAbsolutePath().getParent());
    }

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

    /** @brief Rendering settings shared by Basic and Color vector fields. */
    private static final class VectorRendering {
        final VF mode;
        final Optional<Integer> spacingXY, spacingZ, magnitude;
        final Optional<Boolean> overlay;

        VectorRendering(JsonFields fields, boolean hasZ) {
            mode = readChoice(fields, "vector_field", VF.class);
            spacingXY = readIntegerIf(fields, mode.is(), "vector_spacing_xy", 2);
            spacingZ = readIntegerIf(fields, mode.is() && hasZ, "vector_spacing_z", 2);
            magnitude = readIntegerIf(fields, mode.is(), "vector_magnitude", 2);
            overlay = mode.is() && !hasZ ? Optional.of(fields.bool("overlay")) : Optional.empty();
        }

        void checkOverlayStride(int downsampleXY) {
            if (overlay.orElse(false) && downsampleXY != spacingXY.get()) {
                throw new IllegalArgumentException("overlay requires downsample_xy to equal vector_spacing_xy.");
            }
        }
    }

    /** @brief Reads XY and, for a volume, Z neighborhood geometry. */
    private static NeighborhoodDim readNeighborhood(JsonFields fields, boolean hasZ) {
        int xy = fields.integer("radius_xy", 0);
        Optional<Integer> z = readIntegerIf(fields, hasZ, "radius_z", 0);
        Optional<Double> scale = hasZ ? Optional.of(fields.positiveNumber("z_multiplier")) : Optional.empty();
        return new NeighborhoodDim(xy, z, scale);
    }

    private static Optional<Integer> readIntegerIf(JsonFields fields, boolean enabled, String name, int minimum) {
        return enabled ? Optional.of(fields.integer(name, minimum)) : Optional.empty();
    }

    /** @brief An omitted or null destination disables the raw text export. */
    private static Optional<Path> readVectorDirectory(JsonFields fields, Path directory) {
        return fields.absentOrNull("vector_directory") ? Optional.empty()
                : Optional.of(directory.resolve(fields.string("vector_directory")).normalize());
    }

    private static <E extends Enum<E>> E readChoice(JsonFields fields, String name, Class<E> type) {
        String value = fields.string(name);
        try {
            return Enum.valueOf(type, value);
        } catch (IllegalArgumentException ex) {
            throw new IllegalArgumentException(name + " must be one of " + Arrays.toString(type.getEnumConstants()));
        }
    }

    /** @brief Opens the naturally sorted stack and launches the existing analysis. */
    void run() {
        ImagePlus image = ProcessImage.getImagePlus(imageDirectory.toString(), depth);
        UsrInput settings = new UsrInput(image, neighborhood, heatmap, rendering.mode, coherence,
                vectorDirectory, rendering.overlay, rendering.magnitude, rendering.spacingXY, rendering.spacingZ,
                downsampleXY,
                downsampleZ, smoothingPasses, UsrInput.defaultTolerance);
        new Launcher(settings, saveFormat).run();
    }
}
