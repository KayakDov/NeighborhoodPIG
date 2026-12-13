package fijiPlugin;

import FijiInput.StandaloneConfig;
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
 * @brief Fiji entry point for the Neighborhood PIG dialog and macros.
 * Use main() to launch a standalone analysis from a JSON file.
 * @author dov
 */
public class FijiPlugin implements PlugIn {

    /**
     * @brief Opens the dialog or runs a Fiji macro on the active image.
     * @param string Empty to open the dialog, or one space-separated list of
     *               macro tokens in the order accepted by UsrInput.fromStrings().
     * @throws java.util.NoSuchElementException If a macro runs without an active image.
     * @throws IllegalArgumentException If a macro token has an invalid type or value.
     * @throws ArrayIndexOutOfBoundsException If a required macro token is missing.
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
     * @brief Starts ImageJ if needed and shows its toolbar when available.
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
     * @brief Runs a standalone analysis using the settings in a UTF-8 JSON file.
     *
     * Relative input and raw export directories inside the file use its parent
     * directory as their base. Wrong argument counts, file read failures and
     * invalid settings are reported to standard error with exit status 2.
     *
     * @code{.sh}
     * java -jar dist/NeighborhoodPIG.jar examples/op1.json
     * @endcode
     * @param args Exactly one element, the path to the configuration file.
     * @see UsrInput#fromJson(StandaloneConfig)
     */
    public static void main(String[] args) {
        if (args.length != 1) {
            System.err.println("Usage: java -jar dist/NeighborhoodPIG.jar <config.json>");
            System.exit(2);
        }
        try {
            StandaloneConfig config = StandaloneConfig.read(Paths.get(args[0]));
            UsrInput input = UsrInput.fromJson(config);
            new Launcher(input, config.saveFormat).run();
        } catch (IOException | IllegalArgumentException ex) {
            System.err.println(args[0] + ": " + ex.getMessage());
            System.exit(2);
        }
    }
}
