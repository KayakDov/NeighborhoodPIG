import FijiInput.UsrInput;
import FijiInput.field.VF;
import fijiPlugin.NeighborhoodDim;
import ij.IJ;
import ij.ImagePlus;
import imageWork.TxtSaver;
import imageWork.VecManager2d;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.file.Paths;
import java.util.Locale;
import java.util.Optional;

/** Regression check for the coordinate columns of the raw vector and coherence exports. */
public class RawExportCoordinatesTest {
    public static void main(String[] args) {
        Locale.setDefault(Locale.ROOT);
        checkVolume(VF.Basic);
        checkVolume(VF.None);
    }

    private static void checkVolume(VF mode) {
        ImagePlus image = IJ.createImage("stride test", "8-bit black", 12, 8, 9);
        image.setDimensions(1, 9, 1);
        UsrInput input = new UsrInput(image,
                new NeighborhoodDim(2, Optional.of(1), Optional.of(1.0)),
                false, mode, false, Optional.of(Paths.get(".")), Optional.empty(),
                mode.is() ? Optional.of(2) : Optional.empty(),
                mode.is() ? Optional.of(5) : Optional.empty(),
                mode.is() ? Optional.of(4) : Optional.empty(),
                2, Optional.of(3), 1, 1e-5);
        TxtSaver saver = new TxtSaver(input, null, null, null);
        VecManager2d vectors = new VecManager2d(input.dim);
        float[] coherence = new float[input.dim.layerSize()];
        for (int z = 0; z < input.dim.depth; z++) {
            StringWriter vectorRows = new StringWriter();
            StringWriter coherenceRows = new StringWriter();
            saver.appendSliceToFile(new PrintWriter(vectorRows), vectors,
                    new PrintWriter(coherenceRows), coherence, z);
            checkRows(vectorRows, z);
            checkRows(coherenceRows, z);
        }
    }

    private static void checkRows(StringWriter table, int slice) {
        String[] rows = table.toString().trim().split("\\R");
        if (rows.length != 24) throw new AssertionError("Expected a 6 by 4 grid");
        for (int i = 0; i < rows.length; i++) {
            String[] columns = rows[i].split("\\s+");
            if (Double.parseDouble(columns[0]) != (i % 6) * 2
                    || Double.parseDouble(columns[1]) != (i / 6) * 2
                    || Double.parseDouble(columns[2]) != slice * 3)
                throw new AssertionError("Wrong input voxel coordinates: " + rows[i]);
        }
    }
}
