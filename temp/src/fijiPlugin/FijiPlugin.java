package fijiPlugin;

import FijiInput.UsrDialog;
import FijiInput.UsrInput;
import ij.IJ;
import ij.ImageJ;
import ij.gui.Toolbar;
import ij.plugin.PlugIn;
import javax.swing.SwingUtilities;

/**
 * @brief Fiji entry point for the Neighborhood PIG dialog and macros.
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

        if (string.length() == 0) {
            if(UsrDialog.getIJFrontImage().isPresent()) new UsrDialog();            
            else  IJ.error("Your must select an image.");
        } else
            new Launcher(UsrInput.fromStrings(string.split(" "), UsrDialog.getIJFrontImage().get()), Launcher.Save.png).run();
        
    }

    /**
     * Loads image J. This should be called if this is not being run from Fiji.
     */
    public static void loadImageJ() {
        ImageJ ij = IJ.getInstance();
        if (ij == null) {
            ij = new ImageJ(ImageJ.NO_SHOW); // Start ImageJ without showing the main window initially
        }
        SwingUtilities.invokeLater(new Runnable() {
            @Override
            public void run() {
                Toolbar toolbar = Toolbar.getInstance();

                if (toolbar != null) {
                    toolbar.setVisible(true);
                }
            }
        });
    }
}
