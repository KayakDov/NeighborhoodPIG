package fijiPlugin;

import FijiInput.UsrDialog;
import FijiInput.UsrInput;
import ij.IJ;
import ij.ImageJ;
import ij.gui.Toolbar;
import ij.plugin.PlugIn;
import java.io.IOException;
import java.nio.file.Paths;
import javax.swing.SwingUtilities;

/**
 *
 * @author dov
 */
public class FijiPlugin implements PlugIn {

    /**
     * Executes the Neighborhood PIG plugin. This method is the entry point when
     * the plugin is invoked from the Fiji/ImageJ user interface or via a macro.
     * It can operate in two modes: by displaying a dialog for user input, or by
     * parsing parameters directly from a provided string.
     *
     * <p>
     * If the {@code string} argument is empty, a graphical user interface
     * (dialog box) will be presented to the user to gather all necessary input
     * parameters.
     * </p>
     * <p>
     * If the {@code string} argument is not empty, it is expected to contain
     * space-separated parameters that will be parsed directly. The structure
     * and order of these parameters are critical and depend on the active
     * image's dimensionality (2D or 3D) and the chosen output options (e.g.,
     * generating a vector field).
     * </p>
     * <p>
     * For the precise format and conditional inclusion of parameters when
     * providing them as a string, please refer to the Javadoc of the
     * {@link UsrInput#fromStrings(String[], ij.ImagePlus) UserInput.fromStrings} method.
     * </p>
     *
     * @param string A string containing space-separated user input parameters,
     * or an empty string to prompt the user with a dialog.
     * @throws NullPointerException if no image is currently open in ImageJ when
     * the plugin is launched.
     * @throws NumberFormatException if any string parameter cannot be parsed
     * into its corresponding numeric or boolean type when using string-based
     * input.
     * @throws ArrayIndexOutOfBoundsException if the {@code string} array does
     * not contain enough elements for the required parameters based on the
     * image properties and boolean flags.
     * @throws RuntimeException for other issues during image processing or if
     * internal parameters are inconsistent (e.g., spacing/downsample mismatch
     * if vector field overlay is true).
     */
    @Override
    public void run(String string) {

        if (string.length() == 0)
            if (UsrDialog.getIJFrontImage().isPresent())
                new UsrDialog();
            else
                IJ.error("Your must select an image.");
        else
            new Launcher(UsrInput.fromStrings(string.split(" "), UsrDialog.getIJFrontImage().get()), Launcher.Save.png).run();

    }

    /**
     * Loads image J. This should be called if this is not being run from Fiji.
     */
    public static void loadImageJ() {
        ImageJ ij = IJ.getInstance();
        if (ij == null)
            ij = new ImageJ(ImageJ.NO_SHOW); // Start ImageJ without showing the main window initially
        SwingUtilities.invokeLater(new Runnable() {
            @Override
            public void run() {
                Toolbar toolbar = Toolbar.getInstance();

                if (toolbar != null)
                    toolbar.setVisible(true);
            }
        });
    }

    /**
     * @brief Runs a standalone analysis from a UTF-8 JSON configuration file.
     * @param args A single path to the configuration file.
     */
    public static void main(String[] args) {
        if (args.length != 1) {
            System.err.println("Usage: java -jar NeighborhoodPIG.jar <config.json>");
            System.exit(2);
        }
        try {
            StandaloneConfig.read(Paths.get(args[0])).run();
        } catch (IOException | IllegalArgumentException ex) {
            System.err.println(args[0] + ": " + ex.getMessage());
            System.exit(2);
        }
    }
}
